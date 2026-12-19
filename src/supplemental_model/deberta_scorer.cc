// Copyright 2010-2021, Google Inc.
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are
// met:
//
//     * Redistributions of source code must retain the above copyright
// notice, this list of conditions and the following disclaimer.
//     * Redistributions in binary form must reproduce the above
// copyright notice, this list of conditions and the following disclaimer
// in the documentation and/or other materials provided with the
// distribution.
//     * Neither the name of Google Inc. nor the names of its
// contributors may be used to endorse or promote products derived from
// this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
// "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
// LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
// A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
// OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
// SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
// LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
// DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
// THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

#include "supplemental_model/deberta_scorer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/log/log.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "base/file_util.h"
#include "base/system_util.h"
#include "base/util.h"
#include "onnxruntime_cxx_api.h"
#include "sentencepiece_processor.h"

namespace mozc {
namespace {

constexpr size_t kMaxSequenceLength = 128;
constexpr size_t kMaxCacheSize = 4096;
constexpr absl::string_view kDefaultModelDirName = "deberta-v2-tiny-japanese";
constexpr absl::string_view kSystemModelDir =
    "/usr/lib/mozc/deberta-v2-tiny-japanese";
constexpr absl::string_view kMetaspace = "\xE2\x96\x81";  // U+2581

bool ModelFilesExist(absl::string_view model_dir) {
  return FileUtil::FileExists(FileUtil::JoinPath(model_dir, "model.onnx")).ok() &&
         FileUtil::FileExists(FileUtil::JoinPath(model_dir, "spm.model")).ok();
}

std::string DefaultModelDir() {
  if (const char* env = std::getenv("MOZC_DEBERTA_MODEL_DIR");
      env != nullptr && env[0] != '\0') {
    return env;
  }
  const std::string user_dir = FileUtil::JoinPath(
      SystemUtil::GetUserProfileDirectory(), kDefaultModelDirName);
  if (ModelFilesExist(user_dir)) {
    return user_dir;
  }
  if (ModelFilesExist(kSystemModelDir)) {
    return std::string(kSystemModelDir);
  }
  return user_dir;
}

size_t Utf8CharLength(unsigned char lead) {
  if ((lead & 0x80) == 0) {
    return 1;
  }
  if ((lead & 0xE0) == 0xC0) {
    return 2;
  }
  if ((lead & 0xF0) == 0xE0) {
    return 3;
  }
  if ((lead & 0xF8) == 0xF0) {
    return 4;
  }
  return 1;
}

std::vector<size_t> Utf8CharStarts(absl::string_view text) {
  std::vector<size_t> starts;
  for (size_t i = 0; i < text.size();) {
    starts.push_back(i);
    i += Utf8CharLength(static_cast<unsigned char>(text[i]));
    if (i > text.size()) {
      starts.back() = text.size();
      break;
    }
  }
  starts.push_back(text.size());
  return starts;
}

bool MapPieceOffsets(absl::string_view text,
                     const std::vector<std::string>& pieces,
                     std::vector<std::pair<size_t, size_t>>* offsets) {
  offsets->clear();
  offsets->reserve(pieces.size());
  size_t cursor = 0;
  for (const std::string& piece : pieces) {
    absl::string_view surface = piece;
    const bool had_metaspace = surface.substr(0, kMetaspace.size()) == kMetaspace;
    if (had_metaspace) {
      surface.remove_prefix(kMetaspace.size());
      while (cursor < text.size() &&
             (text[cursor] == ' ' || text[cursor] == '\t')) {
        ++cursor;
      }
    }
    if (surface.empty()) {
      offsets->emplace_back(cursor, cursor);
      continue;
    }
    if (cursor + surface.size() <= text.size() &&
        text.substr(cursor, surface.size()) == surface) {
      offsets->emplace_back(cursor, cursor + surface.size());
      cursor += surface.size();
      continue;
    }
    const size_t found = text.find(surface, cursor);
    if (found == absl::string_view::npos) {
      return false;
    }
    offsets->emplace_back(found, found + surface.size());
    cursor = found + surface.size();
  }
  return true;
}

bool Overlaps(size_t begin, size_t end, size_t span_begin, size_t span_end) {
  return begin < span_end && end > span_begin;
}

float LogProbAt(const float* logits, size_t vocab_size, int64_t token_id) {
  if (token_id < 0 || static_cast<size_t>(token_id) >= vocab_size) {
    return -20.0f;
  }
  float max_logit = logits[0];
  for (size_t i = 1; i < vocab_size; ++i) {
    max_logit = std::max(max_logit, logits[i]);
  }
  float sum = 0.0f;
  for (size_t i = 0; i < vocab_size; ++i) {
    sum += std::exp(logits[i] - max_logit);
  }
  return logits[token_id] - max_logit - std::log(std::max(sum, 1e-8f));
}

}  // namespace

class DebertaScorer::Impl {
 public:
  bool Load(absl::string_view model_dir) {
    absl::MutexLock lock(mutex_);
    const std::string onnx_path = FileUtil::JoinPath(model_dir, "model.onnx");
    const std::string spm_path = FileUtil::JoinPath(model_dir, "spm.model");
    if (!FileUtil::FileExists(onnx_path).ok() ||
        !FileUtil::FileExists(spm_path).ok()) {
      LOG(INFO) << "DeBERTa model files are not found in " << model_dir;
      available_ = false;
      return false;
    }

    try {
      auto processor = std::make_unique<sentencepiece::SentencePieceProcessor>();
      const auto status = processor->Load(spm_path);
      if (!status.ok()) {
        LOG(ERROR) << "Failed to load SentencePiece model: " << status.ToString();
        available_ = false;
        return false;
      }

      const int cls_id = processor->PieceToId("[CLS]");
      const int sep_id = processor->PieceToId("[SEP]");
      const int mask_id = processor->PieceToId("[MASK]");
      if (cls_id == processor->unk_id() || sep_id == processor->unk_id() ||
          mask_id == processor->unk_id()) {
        LOG(ERROR) << "DeBERTa tokenizer is missing CLS/SEP/MASK tokens";
        available_ = false;
        return false;
      }

      std::unordered_set<std::string> vocab;
      vocab.reserve(static_cast<size_t>(processor->GetPieceSize()));
      for (int i = 0; i < processor->GetPieceSize(); ++i) {
        vocab.insert(processor->IdToPiece(i));
      }

      Ort::SessionOptions options;
      options.SetIntraOpNumThreads(4);
      options.SetInterOpNumThreads(1);
      options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
      auto session = std::make_unique<Ort::Session>(env_, onnx_path.c_str(),
                                                    options);

      processor_ = std::move(processor);
      session_ = std::move(session);
      vocab_ = std::move(vocab);
      cls_id_ = cls_id;
      sep_id_ = sep_id;
      mask_id_ = mask_id;
      available_ = true;
      cache_.clear();
      LOG(INFO) << "Loaded DeBERTa reranker from " << model_dir;
      return true;
    } catch (const Ort::Exception& e) {
      LOG(ERROR) << "Failed to load DeBERTa ONNX model: " << e.what();
      available_ = false;
      return false;
    }
  }

  void SetModelDir(absl::string_view model_dir) {
    absl::MutexLock lock(mutex_);
    model_dir_ = std::string(model_dir);
  }

  bool EnsureLoaded() {
    std::string model_dir;
    {
      absl::MutexLock lock(mutex_);
      if (available_) {
        return true;
      }
      model_dir = model_dir_;
    }
    if (!model_dir.empty() && ModelFilesExist(model_dir)) {
      return Load(model_dir);
    }
    return Load(DefaultModelDir());
  }

  bool IsAvailable() const {
    absl::MutexLock lock(mutex_);
    return available_;
  }

  std::optional<float> Score(absl::string_view text) const {
    return ScoreInContext("", text, "");
  }

  static bool IsParticleChar(absl::string_view ch) {
    return ch == "の" || ch == "が" || ch == "を" || ch == "に" || ch == "は" ||
           ch == "へ" || ch == "と" || ch == "も" || ch == "や" || ch == "で" ||
           ch == "か" || ch == "ね" || ch == "よ" || ch == "わ";
  }

  // Juman++ splits sahen verbs such as 帰社した into 帰社 + した.
  static bool StartsWithSahenAuxiliary(absl::string_view text) {
    static constexpr absl::string_view kAuxiliaries[] = {
        "させる", "される", "された", "しない", "します", "した",
        "して",   "しろ",   "せよ",   "する",
    };
    for (const absl::string_view aux : kAuxiliaries) {
      if (absl::StartsWith(text, aux)) {
        return true;
      }
    }
    return false;
  }

  static Util::ScriptType ScriptOf(absl::string_view ch) {
    if (Util::IsScriptType(ch, Util::KANJI)) {
      return Util::KANJI;
    }
    if (Util::IsScriptType(ch, Util::KATAKANA)) {
      return Util::KATAKANA;
    }
    if (Util::IsScriptType(ch, Util::HIRAGANA)) {
      return Util::HIRAGANA;
    }
    return Util::UNKNOWN_SCRIPT;
  }

  // The tiny checkpoint was trained on Juman++-segmented text. Keep kanji
  // compounds intact even when they are absent from the SentencePiece vocab,
  // otherwise words such as 貴社 become two unrelated tokens.
  std::string SegmentText(absl::string_view text) const {
    const std::vector<size_t> starts = Utf8CharStarts(text);
    std::vector<std::string> words;
    size_t char_index = 0;
    while (char_index + 1 < starts.size()) {
      const absl::string_view ch =
          text.substr(starts[char_index], starts[char_index + 1] - starts[char_index]);
      if (IsParticleChar(ch) && char_index > 0) {
        words.emplace_back(ch);
        ++char_index;
        continue;
      }
      const Util::ScriptType script = ScriptOf(ch);
      size_t end = char_index + 1;
      if (script == Util::KANJI || script == Util::KATAKANA) {
        while (end + 1 < starts.size()) {
          const absl::string_view next =
              text.substr(starts[end], starts[end + 1] - starts[end]);
          if (ScriptOf(next) != script) {
            break;
          }
          ++end;
        }
        // Keep okurigana with the stem so 切る/行く stay one token.
        // Multi-kanji sahen nouns keep した/する separate, matching Juman++.
        const bool split_sahen =
            (end - char_index) >= 2 &&
            StartsWithSahenAuxiliary(text.substr(starts[end]));
        if (!split_sahen) {
          while (end + 1 < starts.size()) {
            const absl::string_view next =
                text.substr(starts[end], starts[end + 1] - starts[end]);
            if (ScriptOf(next) != Util::HIRAGANA || IsParticleChar(next)) {
              break;
            }
            ++end;
          }
        }
      } else if (script == Util::HIRAGANA) {
        while (end + 1 < starts.size()) {
          const absl::string_view next =
              text.substr(starts[end], starts[end + 1] - starts[end]);
          if (ScriptOf(next) != Util::HIRAGANA || IsParticleChar(next)) {
            break;
          }
          ++end;
        }
      }
      words.emplace_back(
          text.substr(starts[char_index], starts[end] - starts[char_index]));
      char_index = end;
    }
    return absl::StrJoin(words, " ");
  }

  bool SegmentedSpan(absl::string_view raw, size_t span_begin, size_t span_end,
                     absl::string_view segmented, size_t* seg_begin,
                     size_t* seg_end) const {
    size_t raw_cursor = 0;
    size_t seg_cursor = 0;
    bool found_begin = false;
    bool found_end = false;
    while (seg_cursor <= segmented.size()) {
      if (raw_cursor == span_begin) {
        *seg_begin = seg_cursor;
        found_begin = true;
      }
      if (raw_cursor == span_end) {
        *seg_end = seg_cursor;
        found_end = true;
        break;
      }
      if (seg_cursor == segmented.size()) {
        break;
      }
      if (segmented[seg_cursor] == ' ') {
        ++seg_cursor;
        continue;
      }
      ++raw_cursor;
      ++seg_cursor;
    }
    return found_begin && found_end && *seg_begin < *seg_end;
  }

  std::vector<std::optional<float>> ScoreInContextBatch(
      absl::string_view left, absl::Span<const std::string> candidates,
      absl::string_view right, bool segment_text = true) const {
    std::vector<std::optional<float>> scores(candidates.size());
    if (!available_ || candidates.empty()) {
      return scores;
    }

    struct PendingScore {
      size_t index = 0;
      std::string cache_key;
      std::vector<int64_t> input_ids;
      std::vector<size_t> mask_positions;
    };
    std::vector<PendingScore> pending;
    pending.reserve(candidates.size());

    for (size_t i = 0; i < candidates.size(); ++i) {
      const std::string& candidate = candidates[i];
      if (candidate.empty()) {
        continue;
      }
      const std::string cache_key =
          absl::StrCat(segment_text ? "s" : "u", "\x1e", left, "\x1e",
                       candidate, "\x1e", right);
      {
        absl::MutexLock lock(mutex_);
        const auto it = cache_.find(cache_key);
        if (it != cache_.end()) {
          scores[i] = it->second;
          continue;
        }
      }

      const std::string raw = absl::StrCat(left, candidate, right);
      const std::string text = segment_text ? SegmentText(raw) : raw;
      size_t span_begin = 0;
      size_t span_end = 0;
      const bool mapped_span =
          SegmentedSpan(raw, left.size(), left.size() + candidate.size(), text,
                        &span_begin, &span_end);

      std::vector<std::string> pieces;
      std::vector<int> piece_ids;
      // DebertaV2Tokenizer splits on spaces and prefixes every word with ▁.
      for (const absl::string_view word :
           absl::StrSplit(text, ' ', absl::SkipEmpty())) {
        std::vector<std::string> word_pieces;
        std::vector<int> word_ids;
        const std::string prefixed = absl::StrCat(kMetaspace, word);
        if (!processor_->Encode(prefixed, &word_pieces).ok() ||
            !processor_->Encode(prefixed, &word_ids).ok() ||
            word_pieces.size() != word_ids.size()) {
          pieces.clear();
          piece_ids.clear();
          break;
        }
        pieces.insert(pieces.end(), word_pieces.begin(), word_pieces.end());
        piece_ids.insert(piece_ids.end(), word_ids.begin(), word_ids.end());
      }
      if (piece_ids.empty() || pieces.size() != piece_ids.size()) {
        continue;
      }

      std::vector<std::pair<size_t, size_t>> offsets;
      const bool mapped = MapPieceOffsets(text, pieces, &offsets);

      PendingScore item;
      item.index = i;
      item.cache_key = cache_key;
      item.input_ids.push_back(cls_id_);
      size_t kept_pieces = 0;
      for (const int id : piece_ids) {
        if (item.input_ids.size() + 1 >= kMaxSequenceLength) {
          break;
        }
        item.input_ids.push_back(id);
        ++kept_pieces;
      }
      item.input_ids.push_back(sep_id_);

      for (size_t p = 0; p < kept_pieces; ++p) {
        const bool in_span =
            !mapped_span || !mapped ||
            Overlaps(offsets[p].first, offsets[p].second, span_begin, span_end);
        if (in_span) {
          item.mask_positions.push_back(p + 1);
        }
      }
      if (item.mask_positions.empty()) {
        for (size_t p = 1; p + 1 < item.input_ids.size(); ++p) {
          item.mask_positions.push_back(p);
        }
      }
      pending.push_back(std::move(item));
    }

    if (pending.empty()) {
      return scores;
    }

    struct MaskedRow {
      size_t pending_index = 0;
      size_t mask_position = 0;
      int64_t original_id = 0;
      std::vector<int64_t> input_ids;
    };
    std::vector<MaskedRow> rows;
    for (size_t i = 0; i < pending.size(); ++i) {
      for (const size_t pos : pending[i].mask_positions) {
        MaskedRow row;
        row.pending_index = i;
        row.mask_position = pos;
        row.original_id = pending[i].input_ids[pos];
        row.input_ids = pending[i].input_ids;
        row.input_ids[pos] = mask_id_;
        rows.push_back(std::move(row));
      }
    }
    if (rows.empty()) {
      return scores;
    }

    size_t max_len = 0;
    for (const MaskedRow& row : rows) {
      max_len = std::max(max_len, row.input_ids.size());
    }
    const int64_t batch = static_cast<int64_t>(rows.size());
    const int64_t seq = static_cast<int64_t>(max_len);
    std::vector<int64_t> input_ids(static_cast<size_t>(batch * seq), 0);
    std::vector<int64_t> attention_mask(static_cast<size_t>(batch * seq), 0);
    for (int64_t b = 0; b < batch; ++b) {
      const MaskedRow& row = rows[static_cast<size_t>(b)];
      for (size_t i = 0; i < row.input_ids.size(); ++i) {
        input_ids[static_cast<size_t>(b * seq) + i] = row.input_ids[i];
        attention_mask[static_cast<size_t>(b * seq) + i] = 1;
      }
    }

    try {
      constexpr int64_t kMaxInferenceBatch = 32;
      std::vector<float> sums(pending.size(), 0.0f);
      std::vector<int> counts(pending.size(), 0);
      Ort::MemoryInfo memory_info =
          Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
      const char* input_names[] = {"input_ids", "attention_mask"};
      const char* output_names[] = {"logits"};

      absl::MutexLock lock(mutex_);
      for (int64_t start = 0; start < batch; start += kMaxInferenceBatch) {
        const int64_t chunk =
            std::min(kMaxInferenceBatch, batch - start);
        std::vector<int64_t> chunk_ids(
            static_cast<size_t>(chunk * seq), 0);
        std::vector<int64_t> chunk_mask(
            static_cast<size_t>(chunk * seq), 0);
        for (int64_t b = 0; b < chunk; ++b) {
          const size_t src = static_cast<size_t>((start + b) * seq);
          const size_t dst = static_cast<size_t>(b * seq);
          std::copy(input_ids.begin() + src, input_ids.begin() + src + seq,
                    chunk_ids.begin() + dst);
          std::copy(attention_mask.begin() + src,
                    attention_mask.begin() + src + seq,
                    chunk_mask.begin() + dst);
        }
        const std::array<int64_t, 2> shape = {chunk, seq};
        Ort::Value input_ids_tensor = Ort::Value::CreateTensor<int64_t>(
            memory_info, chunk_ids.data(), chunk_ids.size(), shape.data(),
            shape.size());
        Ort::Value attention_tensor = Ort::Value::CreateTensor<int64_t>(
            memory_info, chunk_mask.data(), chunk_mask.size(), shape.data(),
            shape.size());
        Ort::Value inputs[] = {std::move(input_ids_tensor),
                               std::move(attention_tensor)};
        auto outputs =
            session_->Run(Ort::RunOptions{nullptr}, input_names, inputs, 2,
                          output_names, 1);
        const float* logits = outputs[0].GetTensorData<float>();
        const auto out_shape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
        if (out_shape.size() != 3) {
          LOG(ERROR) << "Unexpected DeBERTa MLM output rank";
          return scores;
        }
        const size_t out_seq = static_cast<size_t>(out_shape[1]);
        const size_t vocab_size = static_cast<size_t>(out_shape[2]);
        for (int64_t b = 0; b < chunk; ++b) {
          const MaskedRow& row = rows[static_cast<size_t>(start + b)];
          const float* token_logits =
              logits + (static_cast<size_t>(b) * out_seq + row.mask_position) *
                           vocab_size;
          sums[row.pending_index] +=
              LogProbAt(token_logits, vocab_size, row.original_id);
          ++counts[row.pending_index];
        }
      }

      for (size_t i = 0; i < pending.size(); ++i) {
        if (counts[i] == 0) {
          continue;
        }
        const float score = sums[i] / static_cast<float>(counts[i]);
        scores[pending[i].index] = score;
        if (cache_.size() >= kMaxCacheSize) {
          cache_.clear();
        }
        cache_.emplace(pending[i].cache_key, score);
      }
    } catch (const Ort::Exception& e) {
      LOG(ERROR) << "DeBERTa inference failed: " << e.what();
    }
    return scores;
  }

  std::optional<float> ScoreInContext(absl::string_view left,
                                      absl::string_view candidate,
                                      absl::string_view right) const {
    const std::string value(candidate);
    const std::vector<std::string> candidates = {value};
    const std::vector<std::optional<float>> scores =
        ScoreInContextBatch(left, candidates, right);
    return scores.empty() ? std::nullopt : scores.front();
  }

  void ClearCache() {
    absl::MutexLock lock(mutex_);
    cache_.clear();
  }

 private:
  Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "mozc_deberta"};
  std::unique_ptr<sentencepiece::SentencePieceProcessor> processor_;
  std::unique_ptr<Ort::Session> session_;
  std::unordered_set<std::string> vocab_;
  int cls_id_ = 1;
  int sep_id_ = 2;
  int mask_id_ = 4;
  bool available_ = false;
  std::string model_dir_;
  mutable absl::Mutex mutex_;
  mutable absl::flat_hash_map<std::string, float> cache_;
};

DebertaScorer::DebertaScorer() : impl_(std::make_unique<Impl>()) {}

DebertaScorer::~DebertaScorer() = default;

bool DebertaScorer::Load(absl::string_view model_dir) {
  return impl_->Load(model_dir);
}

bool DebertaScorer::LoadDefaultModel() { return impl_->Load(DefaultModelDir()); }

void DebertaScorer::SetModelDir(absl::string_view model_dir) {
  impl_->SetModelDir(model_dir);
}

bool DebertaScorer::EnsureLoaded() { return impl_->EnsureLoaded(); }

bool DebertaScorer::IsAvailable() const { return impl_->IsAvailable(); }

std::optional<float> DebertaScorer::Score(absl::string_view text) const {
  return impl_->Score(text);
}

std::optional<float> DebertaScorer::ScoreInContext(
    absl::string_view left, absl::string_view candidate,
    absl::string_view right) const {
  return impl_->ScoreInContext(left, candidate, right);
}

std::vector<std::optional<float>> DebertaScorer::ScoreInContextBatch(
    absl::string_view left, absl::Span<const std::string> candidates,
    absl::string_view right) const {
  return impl_->ScoreInContextBatch(left, candidates, right);
}

std::vector<std::optional<float>> DebertaScorer::ScoreBatch(
    absl::Span<const std::string> texts) const {
  return impl_->ScoreInContextBatch("", texts, "");
}

std::vector<std::optional<float>> DebertaScorer::ScoreUnsegmentedBatch(
    absl::Span<const std::string> texts) const {
  return impl_->ScoreInContextBatch("", texts, "", false);
}

void DebertaScorer::ClearCache() { impl_->ClearCache(); }

DebertaScorer& DebertaScorer::GetDefault() {
  static DebertaScorer* scorer = new DebertaScorer();
  return *scorer;
}

}  // namespace mozc
