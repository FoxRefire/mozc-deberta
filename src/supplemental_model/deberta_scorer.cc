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
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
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
      options.SetIntraOpNumThreads(2);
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

  bool IsAvailable() const { return available_; }

  std::optional<float> Score(absl::string_view text) const {
    if (!available_ || text.empty()) {
      return std::nullopt;
    }

    {
      absl::MutexLock lock(mutex_);
      const auto it = cache_.find(text);
      if (it != cache_.end()) {
        return it->second;
      }
    }

    std::vector<int> piece_ids;
    processor_->Encode(std::string(text), &piece_ids);
    if (piece_ids.empty()) {
      return std::nullopt;
    }

    std::vector<int64_t> input_ids;
    input_ids.reserve(std::min(piece_ids.size() + 2, kMaxSequenceLength));
    input_ids.push_back(kClsId);
    for (const int id : piece_ids) {
      if (input_ids.size() + 1 >= kMaxSequenceLength) {
        break;
      }
      input_ids.push_back(id);
    }
    input_ids.push_back(kSepId);

    std::vector<int64_t> attention_mask(input_ids.size(), 1);
    const std::array<int64_t, 2> shape = {
        1, static_cast<int64_t>(input_ids.size())};

    try {
      Ort::MemoryInfo memory_info =
          Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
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
      const size_t seq_len = input_ids.size();
      if (seq_len <= 2) {
        return std::nullopt;
      }

      // DeBERTa v3 uses an ELECTRA-style discriminator. Negative logits mean
      // the token looks original, so the average log-probability of "original"
      // is used as a naturalness score.
      float sum = 0.0f;
      int count = 0;
      for (size_t i = 1; i + 1 < seq_len; ++i) {
        const float p_original = Sigmoid(-logits[i]);
        sum += std::log(std::max(p_original, 1e-8f));
        ++count;
      }
      const float score = sum / static_cast<float>(count);
      if (cache_.size() >= kMaxCacheSize) {
        cache_.clear();
      }
      cache_.emplace(std::string(text), score);
      return score;
    } catch (const Ort::Exception& e) {
      LOG(ERROR) << "DeBERTa inference failed: " << e.what();
      return std::nullopt;
    }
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
  mutable absl::Mutex mutex_;
  mutable absl::flat_hash_map<std::string, float> cache_;
};

DebertaScorer::DebertaScorer() : impl_(std::make_unique<Impl>()) {}

DebertaScorer::~DebertaScorer() = default;

bool DebertaScorer::Load(absl::string_view model_dir) {
  return impl_->Load(model_dir);
}

bool DebertaScorer::LoadDefaultModel() { return impl_->Load(DefaultModelDir()); }

bool DebertaScorer::IsAvailable() const { return impl_->IsAvailable(); }

std::optional<float> DebertaScorer::Score(absl::string_view text) const {
  return impl_->Score(text);
}

void DebertaScorer::ClearCache() { impl_->ClearCache(); }

DebertaScorer& DebertaScorer::GetDefault() {
  static DebertaScorer* scorer = []() {
    auto* instance = new DebertaScorer();
    instance->LoadDefaultModel();
    return instance;
  }();
  return *scorer;
}

}  // namespace mozc
