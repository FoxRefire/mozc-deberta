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
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/log.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "converter/attribute.h"
#include "prediction/result.h"
#include "protocol/engine_builder.pb.h"
#include "request/conversion_request.h"
#include "supplemental_model/deberta_scorer.h"

namespace mozc {
namespace engine {
namespace {

constexpr int kMaxRescoreCandidates = 8;
constexpr float kCostWeight = 5000.0f;

bool ShouldSkip(const prediction::Result& result) {
  return result.removed || result.value.empty() ||
         (result.attributes & converter::Attribute::USER_DICTIONARY) ||
         (result.attributes & converter::Attribute::COMMAND_CANDIDATE);
}

void ApplyDebertaScores(const ConversionRequest& request,
                        absl::Span<prediction::Result> results) {
  DebertaScorer& scorer = DebertaScorer::GetDefault();
  if (!scorer.IsAvailable() || results.empty()) {
    return;
  }

  const std::string history(request.converter_history_value());
  const size_t n = std::min(results.size(), static_cast<size_t>(kMaxRescoreCandidates));
  for (size_t i = 0; i < n; ++i) {
    prediction::Result& result = results[i];
    if (ShouldSkip(result)) {
      continue;
    }
    const std::string text = absl::StrCat(history, result.value);
    const std::optional<float> score = scorer.Score(text);
    if (!score.has_value()) {
      continue;
    }
    result.cost -= static_cast<int>(std::lround(kCostWeight * (*score + 1.0f)));
    result.attributes |= converter::Attribute::SUPPLEMENTAL_MODEL;
  }
}

}  // namespace

DebertaSupplementalModel::DebertaSupplementalModel() {
  DebertaScorer::GetDefault();
}

bool DebertaSupplementalModel::LoadAsync(const EngineReloadRequest& request) {
  Load(request);
  return true;
}

EngineReloadResponse DebertaSupplementalModel::Load(
    const EngineReloadRequest& request) {
  EngineReloadResponse response;
  DebertaScorer& scorer = DebertaScorer::GetDefault();
  bool ok = false;
  if (!request.file_path().empty()) {
    ok = scorer.Load(request.file_path());
  }
  if (!ok) {
    ok = scorer.LoadDefaultModel();
  }
  // OSS converter_main expects ACCEPTED from the supplemental-model stub.
  response.set_status(EngineReloadResponse::ACCEPTED);
  if (!ok) {
    LOG(INFO) << "DeBERTa supplemental model is unavailable";
  }
  return response;
}

void DebertaSupplementalModel::ClearCache() {
  DebertaScorer::GetDefault().ClearCache();
}

bool DebertaSupplementalModel::IsAvailable() const {
  return DebertaScorer::GetDefault().IsAvailable();
}

void DebertaSupplementalModel::PostCorrect(
    const ConversionRequest& request,
    std::vector<prediction::Result>& results) const {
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
  // Avoid adding hundreds of milliseconds to every keystroke suggestion.
  if (request.request_type() == ConversionRequest::SUGGESTION ||
      request.request_type() == ConversionRequest::PARTIAL_SUGGESTION) {
    return;
  }
  ApplyDebertaScores(request, results);
}

}  // namespace engine
}  // namespace mozc
