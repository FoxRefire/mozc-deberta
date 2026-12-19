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

#include "rewriter/deberta_reranker_rewriter.h"

#include <algorithm>
#include <cmath>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "base/util.h"
#include "converter/attribute.h"
#include "converter/candidate.h"
#include "converter/segments.h"
#include "request/conversion_request.h"
#include "supplemental_model/deberta_scorer.h"

namespace mozc {
namespace {

constexpr int kMaxRerankCandidates = 6;
constexpr int kMaxCostGap = 2500;
constexpr float kCostWeight = 6500.0f;
constexpr int kRerankPasses = 2;

std::string HistoryText(const converter::Segments& segments) {
  std::string text;
  for (const converter::Segment& segment : segments.history_segments()) {
    if (segment.candidates_size() > 0) {
      absl::StrAppend(&text, segment.candidate(0).value);
    }
  }
  return text;
}

std::string SegmentContextValue(const converter::Segment& segment) {
  if (segment.candidates_size() == 0) {
    return "";
  }
  const std::string& top = segment.candidate(0).value;
  if (!Util::IsScriptType(top, Util::HIRAGANA)) {
    return top;
  }
  // Prefer a kanji/katakana neighbor so hiragana tops do not wash out context.
  for (size_t i = 1; i < segment.candidates_size(); ++i) {
    const std::string& value = segment.candidate(i).value;
    if (!Util::IsScriptType(value, Util::HIRAGANA)) {
      return value;
    }
  }
  return top;
}

bool ShouldSkipSegment(const converter::Segment& segment) {
  if (segment.candidates_size() < 2) {
    return true;
  }
  const converter::Candidate& top = segment.candidate(0);
  return (top.attributes & converter::Attribute::USER_DICTIONARY) ||
         (top.attributes & converter::Attribute::COMMAND_CANDIDATE);
}

}  // namespace

int DebertaRerankerRewriter::capability(
    const ConversionRequest& request) const {
  if (request.options().skip_slow_rewriters ||
      request.options().used_in_predictor_realtime_conversion) {
    return RewriterInterface::NOT_AVAILABLE;
  }
  return RewriterInterface::CONVERSION;
}

bool DebertaRerankerRewriter::Rewrite(const ConversionRequest& request,
                                      converter::Segments* segments) const {
  if (request.options().skip_slow_rewriters ||
      request.options().used_in_predictor_realtime_conversion ||
      request.request_type() != ConversionRequest::CONVERSION) {
    return false;
  }

  DebertaScorer& scorer = DebertaScorer::GetDefault();
  if (!scorer.EnsureLoaded()) {
    return false;
  }
  if (segments == nullptr || segments->conversion_segments_size() == 0) {
    return false;
  }

  const std::string history = HistoryText(*segments);
  bool modified = false;

  std::vector<std::vector<int>> original_costs(
      segments->conversion_segments_size());
  for (size_t i = 0; i < segments->conversion_segments_size(); ++i) {
    const converter::Segment& segment = segments->conversion_segment(i);
    const int candidate_count = std::min(
        static_cast<int>(segment.candidates_size()), kMaxRerankCandidates);
    original_costs[i].reserve(candidate_count);
    for (int k = 0; k < candidate_count; ++k) {
      original_costs[i].push_back(segment.candidate(k).cost);
    }
  }

  auto build_context = [&](size_t index, std::string* left, std::string* right) {
    *left = history;
    for (size_t j = 0; j < index; ++j) {
      absl::StrAppend(left, SegmentContextValue(segments->conversion_segment(j)));
    }
    right->clear();
    for (size_t j = index + 1; j < segments->conversion_segments_size(); ++j) {
      absl::StrAppend(right,
                      SegmentContextValue(segments->conversion_segment(j)));
    }
  };

  auto score_segment = [&](size_t index, converter::Segment* segment,
                           std::vector<std::optional<float>>* scores,
                           float* min_score) {
    scores->assign(original_costs[index].size(), std::nullopt);
    *min_score = 0.0f;
    if (ShouldSkipSegment(*segment) || original_costs[index].empty()) {
      return false;
    }

    std::string left;
    std::string right;
    build_context(index, &left, &right);

    const int best_cost = *std::min_element(original_costs[index].begin(),
                                            original_costs[index].end());
    std::vector<std::string> values;
    std::vector<int> scored_indexes;
    values.reserve(original_costs[index].size());
    scored_indexes.reserve(original_costs[index].size());
    for (int k = 0; k < static_cast<int>(original_costs[index].size()); ++k) {
      // Only rerank candidates that Mozc already considers plausible.
      if (original_costs[index][k] > best_cost + kMaxCostGap) {
        continue;
      }
      values.push_back(segment->candidate(k).value);
      scored_indexes.push_back(k);
    }
    if (values.empty()) {
      return false;
    }

    const std::vector<std::optional<float>> batch =
        scorer.ScoreInContextBatch(left, absl::MakeSpan(values), right);
    bool scored_any = false;
    for (size_t n = 0; n < scored_indexes.size(); ++n) {
      const int k = scored_indexes[n];
      (*scores)[k] = batch[n];
      if (!batch[n].has_value()) {
        continue;
      }
      if (!scored_any || *batch[n] < *min_score) {
        *min_score = *batch[n];
      }
      scored_any = true;
    }
    return scored_any;
  };

  auto rerank_segment = [&](size_t index, converter::Segment* segment,
                            const std::vector<std::optional<float>>& scores,
                            float min_score) {
    const int candidate_count = static_cast<int>(original_costs[index].size());
    std::vector<std::pair<float, int>> ranked;
    ranked.reserve(candidate_count);
    for (int k = 0; k < candidate_count; ++k) {
      float combined = static_cast<float>(-original_costs[index][k]);
      if (scores[k].has_value()) {
        combined += kCostWeight * (*scores[k] - min_score);
      }
      ranked.emplace_back(combined, k);
    }

    std::stable_sort(ranked.begin(), ranked.end(),
                     [](const std::pair<float, int>& lhs,
                        const std::pair<float, int>& rhs) {
                       if (lhs.first != rhs.first) {
                         return lhs.first > rhs.first;
                       }
                       return lhs.second < rhs.second;
                     });

    std::vector<int> current_order(candidate_count);
    for (int k = 0; k < candidate_count; ++k) {
      current_order[k] = k;
    }
    for (int new_index = 0; new_index < candidate_count; ++new_index) {
      const int original_index = ranked[new_index].second;
      const auto it =
          std::find(current_order.begin() + new_index, current_order.end(),
                    original_index);
      const int current_index = static_cast<int>(it - current_order.begin());
      if (current_index != new_index) {
        segment->move_candidate(current_index, new_index);
        const int moved = current_order[current_index];
        current_order.erase(current_order.begin() + current_index);
        current_order.insert(current_order.begin() + new_index, moved);
        const int moved_cost = original_costs[index][current_index];
        original_costs[index].erase(original_costs[index].begin() +
                                    current_index);
        original_costs[index].insert(original_costs[index].begin() + new_index,
                                     moved_cost);
        modified = true;
      }
    }
  };

  // First pass uses Mozc tops. Second pass rescoring uses the updated context,
  // which is required for sentences such as 貴社の記者が汽車で帰社した.
  for (int pass = 0; pass < kRerankPasses; ++pass) {
    for (size_t i = 0; i < segments->conversion_segments_size(); ++i) {
      converter::Segment* segment = segments->mutable_conversion_segment(i);
      std::vector<std::optional<float>> scores;
      float min_score = 0.0f;
      if (!score_segment(i, segment, &scores, &min_score)) {
        continue;
      }
      rerank_segment(i, segment, scores, min_score);
    }
  }

  for (size_t i = 0; i < segments->conversion_segments_size(); ++i) {
    converter::Segment* segment = segments->mutable_conversion_segment(i);
    std::vector<std::optional<float>> scores;
    float min_score = 0.0f;
    if (!score_segment(i, segment, &scores, &min_score)) {
      continue;
    }
    for (int k = 0; k < static_cast<int>(original_costs[i].size()); ++k) {
      if (!scores[k].has_value()) {
        continue;
      }
      converter::Candidate* candidate = segment->mutable_candidate(k);
      candidate->cost =
          original_costs[i][k] -
          static_cast<int>(
              std::lround(kCostWeight * (*scores[k] - min_score)));
      candidate->attributes |= converter::Attribute::SUPPLEMENTAL_MODEL;
      modified = true;
    }
  }

  return modified;
}

}  // namespace mozc
