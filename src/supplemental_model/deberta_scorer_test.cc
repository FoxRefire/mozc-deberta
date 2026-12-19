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

#include <cstdlib>
#include <optional>
#include <string>
#include <vector>

#include "testing/gunit.h"

namespace mozc {
namespace {

TEST(DebertaScorerTest, MissingModelIsUnavailable) {
  DebertaScorer scorer;
  EXPECT_FALSE(scorer.Load("/path/does/not/exist"));
  EXPECT_FALSE(scorer.IsAvailable());
  EXPECT_FALSE(scorer.Score("橋を渡る").has_value());
  EXPECT_FALSE(scorer.ScoreInContext("川に", "橋", "をかける").has_value());
}

TEST(DebertaScorerTest, HomophoneNaturalness) {
  const char* model_dir = std::getenv("MOZC_DEBERTA_MODEL_DIR");
  DebertaScorer scorer;
  if (model_dir == nullptr || !scorer.Load(model_dir)) {
    GTEST_SKIP() << "DeBERTa model is not available";
  }
  const auto good = scorer.Score("橋を渡る");
  const auto bad = scorer.Score("箸を渡る");
  ASSERT_TRUE(good.has_value());
  ASSERT_TRUE(bad.has_value());
  EXPECT_GT(*good, *bad);

  const auto good_span = scorer.ScoreInContext("川に", "橋", "をかける");
  const auto bad_span = scorer.ScoreInContext("川に", "箸", "をかける");
  ASSERT_TRUE(good_span.has_value());
  ASSERT_TRUE(bad_span.has_value());
  EXPECT_GT(*good_span, *bad_span);

  const std::vector<std::string> candidates = {"橋", "箸"};
  const std::vector<std::optional<float>> batch =
      scorer.ScoreInContextBatch("川に", candidates, "をかける");
  ASSERT_EQ(batch.size(), 2);
  ASSERT_TRUE(batch[0].has_value());
  ASSERT_TRUE(batch[1].has_value());
  EXPECT_GT(*batch[0], *batch[1]);
}

}  // namespace
}  // namespace mozc
