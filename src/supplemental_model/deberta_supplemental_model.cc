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

#include <cstdlib>
#include <string>
#include <vector>

#include "absl/log/log.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "base/file_util.h"
#include "base/system_util.h"
#include "prediction/result.h"
#include "protocol/engine_builder.pb.h"
#include "request/conversion_request.h"
#include "supplemental_model/deberta_scorer.h"

namespace mozc {
namespace engine {
namespace {

constexpr absl::string_view kDefaultModelDirName = "deberta-v3-base-japanese";
constexpr absl::string_view kSystemModelDir =
    "/usr/lib/mozc/deberta-v3-base-japanese";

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
  // Explicit conversion is reranked by DebertaRerankerRewriter. Suggestion,
  // prediction, and realtime conversion must stay on the Mozc path only.
  (void)request;
  (void)results;
}

void DebertaSupplementalModel::RescoreResults(
    const ConversionRequest& request,
    absl::Span<prediction::Result> results) const {
  (void)request;
  (void)results;
}

}  // namespace engine
}  // namespace mozc
