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
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/log/log.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "base/file_util.h"
#include "base/system_util.h"
#include "onnxruntime_cxx_api.h"
#include "sentencepiece_processor.h"

namespace mozc {
namespace {

constexpr int64_t kClsId = 96871;
constexpr int64_t kSepId = 96868;
constexpr size_t kMaxSequenceLength = 128;
constexpr size_t kMaxCacheSize = 4096;
constexpr absl::string_view kDefaultModelDirName = "deberta-v3-base-japanese";
constexpr absl::string_view kSystemModelDir =
    "/usr/lib/mozc/deberta-v3-base-japanese";
constexpr absl::string_view kMetaspace = "\xE2\x96\x81";  // U+2581

float Sigmoid(float x) {
  if (x >= 0.0f) {
    const float z = std::exp(-x);
    return 1.0f / (1.0f + z);
  }
  const float z = std::exp(x);
  return z / (1.0f + z);
}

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

      Ort::SessionOptions options;
      // Conversion is on-demand, so a few threads keep reranking responsive.
      options.SetIntraOpNumThreads(4);
      options.SetInterOpNumThreads(1);
      options.DisableCpuMemArena();
      options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
      auto session = std::make_unique<Ort::Session>(env_, onnx_path.c_str(),
                                                    options);

      processor_ = std::move(processor);
      session_ = std::move(session);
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

  std::optional<float> ScoreFromLogits(
      const float* logits, size_t seq_len, size_t kept_pieces, bool mapped,
      const std::vector<std::pair<size_t, size_t>>& offsets, size_t span_begin,
      size_t span_end) const {
    if (seq_len <= 2) {
      return std::nullopt;
    }
    // DeBERTa v3 uses an ELECTRA-style discriminator. Negative logits mean
    // the token looks original. Average only the candidate-span tokens so
    // shared context does not wash out homophone differences.
    float sum = 0.0f;
    int count = 0;
    for (size_t i = 0; i < kept_pieces; ++i) {
      const bool in_span =
          !mapped || Overlaps(offsets[i].first, offsets[i].second, span_begin,
                              span_end);
      if (!in_span) {
        continue;
      }
      const float p_original = Sigmoid(-logits[i + 1]);
      sum += std::log(std::max(p_original, 1e-8f));
      ++count;
    }
    if (count == 0) {
      for (size_t i = 1; i + 1 < seq_len; ++i) {
        const float p_original = Sigmoid(-logits[i]);
        sum += std::log(std::max(p_original, 1e-8f));
        ++count;
      }
    }
    if (count == 0) {
      return std::nullopt;
    }
    return sum / static_cast<float>(count);
  }

  std::vector<std::optional<float>> ScoreInContextBatch(
      absl::string_view left, absl::Span<const std::string> candidates,
      absl::string_view right) const {
    std::vector<std::optional<float>> scores(candidates.size());
    if (!available_ || candidates.empty()) {
      return scores;
    }

    struct PendingScore {
      size_t index = 0;
      std::string cache_key;
      std::string text;
      size_t span_begin = 0;
      size_t span_end = 0;
      std::vector<std::pair<size_t, size_t>> offsets;
      bool mapped = false;
      std::vector<int64_t> input_ids;
      size_t kept_pieces = 0;
    };
    std::vector<PendingScore> pending;
    pending.reserve(candidates.size());

    for (size_t i = 0; i < candidates.size(); ++i) {
      const std::string& candidate = candidates[i];
      if (candidate.empty()) {
        continue;
      }
      const std::string cache_key =
          absl::StrCat(left, "\x1e", candidate, "\x1e", right);
      {
        absl::MutexLock lock(mutex_);
        const auto it = cache_.find(cache_key);
        if (it != cache_.end()) {
          scores[i] = it->second;
          continue;
        }
      }

      PendingScore item;
      item.index = i;
      item.cache_key = cache_key;
      item.text = absl::StrCat(left, candidate, right);
      item.span_begin = left.size();
      item.span_end = item.span_begin + candidate.size();

      std::vector<std::string> pieces;
      std::vector<int> piece_ids;
      if (!processor_->Encode(item.text, &pieces).ok() ||
          !processor_->Encode(item.text, &piece_ids).ok() || piece_ids.empty() ||
          pieces.size() != piece_ids.size()) {
        continue;
      }
      item.mapped = MapPieceOffsets(item.text, pieces, &item.offsets);
      item.input_ids.push_back(kClsId);
      for (const int id : piece_ids) {
        if (item.input_ids.size() + 1 >= kMaxSequenceLength) {
          break;
        }
        item.input_ids.push_back(id);
        ++item.kept_pieces;
      }
      item.input_ids.push_back(kSepId);
      pending.push_back(std::move(item));
    }

    if (pending.empty()) {
      return scores;
    }

    size_t max_len = 0;
    for (const PendingScore& item : pending) {
      max_len = std::max(max_len, item.input_ids.size());
    }
    const int64_t batch = static_cast<int64_t>(pending.size());
    const int64_t seq = static_cast<int64_t>(max_len);
    std::vector<int64_t> input_ids(static_cast<size_t>(batch * seq), 0);
    std::vector<int64_t> attention_mask(static_cast<size_t>(batch * seq), 0);
    for (int64_t b = 0; b < batch; ++b) {
      const PendingScore& item = pending[static_cast<size_t>(b)];
      for (size_t i = 0; i < item.input_ids.size(); ++i) {
        input_ids[static_cast<size_t>(b * seq) + i] = item.input_ids[i];
        attention_mask[static_cast<size_t>(b * seq) + i] = 1;
      }
    }

    try {
      const std::array<int64_t, 2> shape = {batch, seq};
      Ort::MemoryInfo memory_info =
          Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
      Ort::Value input_ids_tensor = Ort::Value::CreateTensor<int64_t>(
          memory_info, input_ids.data(), input_ids.size(), shape.data(),
          shape.size());
      Ort::Value attention_tensor = Ort::Value::CreateTensor<int64_t>(
          memory_info, attention_mask.data(), attention_mask.size(),
          shape.data(), shape.size());

      const char* input_names[] = {"input_ids", "attention_mask"};
      const char* output_names[] = {"logits"};
      Ort::Value inputs[] = {std::move(input_ids_tensor),
                             std::move(attention_tensor)};

      absl::MutexLock lock(mutex_);
      auto outputs = session_->Run(Ort::RunOptions{nullptr}, input_names, inputs,
                                   2, output_names, 1);
      const float* logits = outputs[0].GetTensorData<float>();
      const auto out_shape =
          outputs[0].GetTensorTypeAndShapeInfo().GetShape();
      const size_t out_seq =
          out_shape.size() >= 2 ? static_cast<size_t>(out_shape.back())
                                : static_cast<size_t>(seq);

      for (int64_t b = 0; b < batch; ++b) {
        const PendingScore& item = pending[static_cast<size_t>(b)];
        const float* row = logits + static_cast<size_t>(b) * out_seq;
        const std::optional<float> score = ScoreFromLogits(
            row, item.input_ids.size(), item.kept_pieces, item.mapped,
            item.offsets, item.span_begin, item.span_end);
        if (!score.has_value()) {
          continue;
        }
        scores[item.index] = score;
        if (cache_.size() >= kMaxCacheSize) {
          cache_.clear();
        }
        cache_.emplace(item.cache_key, *score);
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

void DebertaScorer::ClearCache() { impl_->ClearCache(); }

DebertaScorer& DebertaScorer::GetDefault() {
  static DebertaScorer* scorer = new DebertaScorer();
  return *scorer;
}

}  // namespace mozc
