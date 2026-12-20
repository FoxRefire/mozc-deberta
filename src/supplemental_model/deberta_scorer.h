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

#ifndef MOZC_SUPPLEMENTAL_MODEL_DEBERTA_SCORER_H_
#define MOZC_SUPPLEMENTAL_MODEL_DEBERTA_SCORER_H_

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/strings/string_view.h"
#include "absl/types/span.h"

namespace mozc {

// Scores Japanese text with ku-nlp/deberta-v3-base-japanese.
// Higher scores mean the text is more natural.
class DebertaScorer {
 public:
  DebertaScorer();
  ~DebertaScorer();

  DebertaScorer(const DebertaScorer&) = delete;
  DebertaScorer& operator=(const DebertaScorer&) = delete;

  // Loads model.onnx and spm.model from `model_dir`.
  bool Load(absl::string_view model_dir);

  // Loads from MOZC_DEBERTA_MODEL_DIR or the default user profile path.
  bool LoadDefaultModel();

  // Remembers a model directory without loading the ONNX session yet.
  void SetModelDir(absl::string_view model_dir);

  // Loads the remembered or default model on first use.
  bool EnsureLoaded();

  bool IsAvailable() const;

  // Returns a length-normalized naturalness score. Empty when scoring fails.
  std::optional<float> Score(absl::string_view text) const;

  // Scores only the candidate span inside `left + candidate + right`.
  // Higher scores mean the candidate is more natural in that context.
  std::optional<float> ScoreInContext(absl::string_view left,
                                      absl::string_view candidate,
                                      absl::string_view right) const;

  // Scores several candidates that share the same left/right context.
  std::vector<std::optional<float>> ScoreInContextBatch(
      absl::string_view left, absl::Span<const std::string> candidates,
      absl::string_view right) const;

  // Scores complete sentences. Higher scores mean more natural text.
  std::vector<std::optional<float>> ScoreBatch(
      absl::Span<const std::string> texts) const;

  // Scores sentences as raw text. Kept for callers that previously
  // distinguished segmented and unsegmented inputs.
  std::vector<std::optional<float>> ScoreUnsegmentedBatch(
      absl::Span<const std::string> texts) const;

  void ClearCache();

  // Process-wide scorer shared by the supplemental model and rewriters.
  static DebertaScorer& GetDefault();

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace mozc

#endif  // MOZC_SUPPLEMENTAL_MODEL_DEBERTA_SCORER_H_
