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

#include "supplemental_model/deberta_supplemental_model.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/log.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "base/file_util.h"
#include "base/system_util.h"
#include "converter/attribute.h"
#include "prediction/result.h"
#include "protocol/engine_builder.pb.h"
#include "request/conversion_request.h"
#include "supplemental_model/deberta_scorer.h"

namespace mozc {
namespace engine {
namespace {

constexpr int kMaxRescoreCandidates = 6;
constexpr float kCostWeight = 8000.0f;
constexpr absl::string_view kDefaultModelDirName = "deberta-v3-base-japanese";
constexpr absl::string_view kSystemModelDir =
    "/usr/lib/mozc/deberta-v3-base-japanese";

bool ShouldSkip(const prediction::Result& result) {
  return result.removed || result.value.empty() ||
         (result.attributes & converter::Attribute::USER_DICTIONARY) ||
         (result.attributes & converter::Attribute::COMMAND_CANDIDATE);
}

bool ShouldSkipDebertaRequest(const ConversionRequest& request) {
  // Realtime conversion reuses the conversion pipeline on every keystroke.
  return request.request_type() != ConversionRequest::CONVERSION ||
         request.options().used_in_predictor_realtime_conversion ||
         request.options().skip_slow_rewriters;
}

bool DefaultModelFilesExist() {
  if (const char* env = std::getenv("MOZC_DEBERTA_MODEL_DIR");
      env != nullptr && env[0] != '\0') {
    return FileUtil::FileExists(FileUtil::JoinPath(env, "model.onnx")).ok() &&
           FileUtil::FileExists(FileUtil::JoinPath(env, "spm.model")).ok();
  }
  const std::string user_dir = FileUtil::JoinPath(
      SystemUtil::GetUserProfileDirectory(), kDefaultModelDirName);
  if (FileUtil::FileExists(FileUtil::JoinPath(user_dir, "model.onnx")).ok() &&
      FileUtil::FileExists(FileUtil::JoinPath(user_dir, "spm.model")).ok()) {
    return true;
  }
  return FileUtil::FileExists(FileUtil::JoinPath(kSystemModelDir, "model.onnx"))
             .ok() &&
         FileUtil::FileExists(FileUtil::JoinPath(kSystemModelDir, "spm.model"))
             .ok();
}

bool EnsureScorerLoaded() {
  return DebertaScorer::GetDefault().EnsureLoaded();
}

void ApplyDebertaScores(const ConversionRequest& request,
                        absl::Span<prediction::Result> results) {
  if (!EnsureScorerLoaded() || results.empty()) {
    return;
  }
  DebertaScorer& scorer = DebertaScorer::GetDefault();

  const std::string history(request.converter_history_value());
  const size_t n = std::min(results.size(), static_cast<size_t>(kMaxRescoreCandidates));
  for (size_t i = 0; i < n; ++i) {
    prediction::Result& result = results[i];
    if (ShouldSkip(result)) {
      continue;
    }
    const std::optional<float> score =
        scorer.ScoreInContext(history, result.value, "");
    if (!score.has_value()) {
      continue;
    }
    result.cost -= static_cast<int>(std::lround(kCostWeight * (*score + 1.0f)));
    result.attributes |= converter::Attribute::SUPPLEMENTAL_MODEL;
  }
}

}  // namespace

bool DebertaSupplementalModel::LoadAsync(const EngineReloadRequest& request) {
  Load(request);
  return true;
}

EngineReloadResponse DebertaSupplementalModel::Load(
    const EngineReloadRequest& request) {
  EngineReloadResponse response;
  DebertaScorer& scorer = DebertaScorer::GetDefault();
  if (!request.file_path().empty() &&
      FileUtil::FileExists(FileUtil::JoinPath(request.file_path(), "model.onnx"))
          .ok() &&
      FileUtil::FileExists(FileUtil::JoinPath(request.file_path(), "spm.model"))
          .ok()) {
    scorer.SetModelDir(request.file_path());
  }
  // Keep server startup and composition light. The ONNX session is created on
  // the first conversion request.
  // OSS converter_main expects ACCEPTED from the supplemental-model stub.
  response.set_status(EngineReloadResponse::ACCEPTED);
  if (!DefaultModelFilesExist() && request.file_path().empty()) {
    LOG(INFO) << "DeBERTa supplemental model is unavailable";
  }
  return response;
}

void DebertaSupplementalModel::ClearCache() {
  DebertaScorer::GetDefault().ClearCache();
}

bool DebertaSupplementalModel::IsAvailable() const {
  return DebertaScorer::GetDefault().IsAvailable() || DefaultModelFilesExist();
}

void DebertaSupplementalModel::PostCorrect(
    const ConversionRequest& request,
    std::vector<prediction::Result>& results) const {
  if (ShouldSkipDebertaRequest(request)) {
    return;
  }
  ApplyDebertaScores(request, absl::MakeSpan(results));
  std::stable_sort(results.begin(), results.end(),
                   [](const prediction::Result& lhs,
                      const prediction::Result& rhs) {
                     return lhs.cost < rhs.cost;
                   });
}

void DebertaSupplementalModel::RescoreResults(
    const ConversionRequest& request,
    absl::Span<prediction::Result> results) const {
  if (ShouldSkipDebertaRequest(request)) {
    return;
  }
  ApplyDebertaScores(request, results);
}

}  // namespace engine
}  // namespace mozc
