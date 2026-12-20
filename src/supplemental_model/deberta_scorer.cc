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
constexpr int64_t kMaxInferenceBatch = 8;
constexpr absl::string_view kDefaultModelDirName = "deberta-v3-base-japanese";
constexpr absl::string_view kSystemModelDir =
    "/usr/lib/mozc/deberta-v3-base-japanese";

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
      options.SetIntraOpNumThreads(4);
      options.SetInterOpNumThreads(1);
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
    const std::string value(text);
    const std::vector<std::string> texts = {value};
    const std::vector<std::optional<float>> scores = ScoreBatch(texts);
    return scores.empty() ? std::nullopt : scores.front();
  }

  std::vector<std::optional<float>> ScoreBatch(
      absl::Span<const std::string> texts) const {
    std::vector<std::optional<float>> scores(texts.size());
    if (!available_ || texts.empty()) {
      return scores;
    }

    struct PendingScore {
      size_t index = 0;
      std::string cache_key;
      std::vector<int64_t> input_ids;
    };
    std::vector<PendingScore> pending;
    pending.reserve(texts.size());

    for (size_t i = 0; i < texts.size(); ++i) {
      if (texts[i].empty()) {
        continue;
      }
      {
        absl::MutexLock lock(mutex_);
        const auto it = cache_.find(texts[i]);
        if (it != cache_.end()) {
          scores[i] = it->second;
          continue;
        }
      }

      std::vector<int> piece_ids;
      processor_->Encode(texts[i], &piece_ids);
      if (piece_ids.empty()) {
        continue;
      }

      PendingScore item;
      item.index = i;
      item.cache_key = texts[i];
      item.input_ids.reserve(
          std::min(piece_ids.size() + 2, kMaxSequenceLength));
      item.input_ids.push_back(kClsId);
      for (const int id : piece_ids) {
        if (item.input_ids.size() + 1 >= kMaxSequenceLength) {
          break;
        }
        item.input_ids.push_back(id);
      }
      item.input_ids.push_back(kSepId);
      if (item.input_ids.size() <= 2) {
        continue;
      }
      pending.push_back(std::move(item));
    }

    if (pending.empty()) {
      return scores;
    }

    try {
      Ort::MemoryInfo memory_info =
          Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
      const char* input_names[] = {"input_ids", "attention_mask"};
      const char* output_names[] = {"logits"};

      absl::MutexLock lock(mutex_);
      for (size_t start = 0; start < pending.size();
           start += static_cast<size_t>(kMaxInferenceBatch)) {
        const size_t chunk = std::min(static_cast<size_t>(kMaxInferenceBatch),
                                      pending.size() - start);
        size_t max_len = 0;
        for (size_t b = 0; b < chunk; ++b) {
          max_len = std::max(max_len, pending[start + b].input_ids.size());
        }
        const int64_t batch = static_cast<int64_t>(chunk);
        const int64_t seq = static_cast<int64_t>(max_len);
        std::vector<int64_t> input_ids(static_cast<size_t>(batch * seq), 0);
        std::vector<int64_t> attention_mask(static_cast<size_t>(batch * seq), 0);
        for (size_t b = 0; b < chunk; ++b) {
          const std::vector<int64_t>& ids = pending[start + b].input_ids;
          for (size_t i = 0; i < ids.size(); ++i) {
            input_ids[b * max_len + i] = ids[i];
            attention_mask[b * max_len + i] = 1;
          }
        }

        const std::array<int64_t, 2> shape = {batch, seq};
        Ort::Value input_ids_tensor = Ort::Value::CreateTensor<int64_t>(
            memory_info, input_ids.data(), input_ids.size(), shape.data(),
            shape.size());
        Ort::Value attention_tensor = Ort::Value::CreateTensor<int64_t>(
            memory_info, attention_mask.data(), attention_mask.size(),
            shape.data(), shape.size());
        Ort::Value inputs[] = {std::move(input_ids_tensor),
                               std::move(attention_tensor)};
        auto outputs =
            session_->Run(Ort::RunOptions{nullptr}, input_names, inputs, 2,
                          output_names, 1);
        const float* logits = outputs[0].GetTensorData<float>();
        const auto out_shape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
        if (out_shape.size() != 2) {
          LOG(ERROR) << "Unexpected DeBERTa RTD output rank";
          return scores;
        }

        for (size_t b = 0; b < chunk; ++b) {
          const std::vector<int64_t>& ids = pending[start + b].input_ids;
          float sum = 0.0f;
          int count = 0;
          // DeBERTa v3 uses an ELECTRA-style discriminator. Negative logits
          // mean the token looks original.
          for (size_t i = 1; i + 1 < ids.size(); ++i) {
            const float p_original =
                Sigmoid(-logits[b * max_len + i]);
            sum += std::log(std::max(p_original, 1e-8f));
            ++count;
          }
          if (count == 0) {
            continue;
          }
          const float score = sum / static_cast<float>(count);
          scores[pending[start + b].index] = score;
          if (cache_.size() >= kMaxCacheSize) {
            cache_.clear();
          }
          cache_.emplace(pending[start + b].cache_key, score);
        }
      }
    } catch (const Ort::Exception& e) {
      LOG(ERROR) << "DeBERTa inference failed: " << e.what();
    }
    return scores;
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
  return Score(absl::StrCat(left, candidate, right));
}

std::vector<std::optional<float>> DebertaScorer::ScoreInContextBatch(
    absl::string_view left, absl::Span<const std::string> candidates,
    absl::string_view right) const {
  std::vector<std::string> texts;
  texts.reserve(candidates.size());
  for (const std::string& candidate : candidates) {
    texts.push_back(absl::StrCat(left, candidate, right));
  }
  return ScoreBatch(texts);
}

std::vector<std::optional<float>> DebertaScorer::ScoreBatch(
    absl::Span<const std::string> texts) const {
  return impl_->ScoreBatch(texts);
}

std::vector<std::optional<float>> DebertaScorer::ScoreUnsegmentedBatch(
    absl::Span<const std::string> texts) const {
  return impl_->ScoreBatch(texts);
}

void DebertaScorer::ClearCache() { impl_->ClearCache(); }

DebertaScorer& DebertaScorer::GetDefault() {
  static DebertaScorer* scorer = new DebertaScorer();
  return *scorer;
}

}  // namespace mozc
