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
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "base/util.h"
#include "converter/attribute.h"
#include "converter/candidate.h"
#include "converter/segments.h"
#include "request/conversion_request.h"
#include "supplemental_model/deberta_scorer.h"

namespace mozc {
namespace {

constexpr int kMaxCandidatesPerSegment = 8;
constexpr int kFullEnumerationLimit = 27;
constexpr int kCostBeamWidth = 32;
constexpr int kMaxScoredPaths = 32;
constexpr int kMaxCostGap = 5000;
constexpr float kRepeatPenalty = 0.15f;
constexpr float kCostDivisor = 12000.0f;

bool IsExplicitConversion(const ConversionRequest& request) {
  return request.request_type() == ConversionRequest::CONVERSION &&
         !request.options().skip_slow_rewriters &&
         !request.options().used_in_predictor_realtime_conversion;
}

std::string HistoryText(const converter::Segments& segments) {
  std::string text;
  for (const converter::Segment& segment : segments.history_segments()) {
    if (segment.candidates_size() > 0) {
      absl::StrAppend(&text, segment.candidate(0).value);
    }
  }
  return text;
}

std::string ContentValue(const converter::Candidate& candidate) {
  if (!candidate.content_value.empty()) {
    return candidate.content_value;
  }
  return candidate.value;
}

bool HasKanji(absl::string_view text) {
  return Util::ContainsScriptType(text, Util::KANJI);
}

bool ShouldSkipSegment(const converter::Segment& segment) {
  if (segment.candidates_size() == 0) {
    return true;
  }
  const converter::Candidate& top = segment.candidate(0);
  return (top.attributes & converter::Attribute::USER_DICTIONARY) ||
         (top.attributes & converter::Attribute::COMMAND_CANDIDATE);
}

int RepeatCount(absl::Span<const std::string> contents) {
  absl::flat_hash_map<std::string, int> counts;
  int repeats = 0;
  for (const std::string& content : contents) {
    if (content.empty()) {
      continue;
    }
    const int next = ++counts[content];
    if (next > 1) {
      ++repeats;
    }
  }
  return repeats;
}

void MoveCandidateToFront(converter::Segment* segment, int index) {
  if (index > 0) {
    segment->move_candidate(index, 0);
  }
}

float CombinedScore(float model_score, int repeats, int cost) {
  return model_score - kRepeatPenalty * static_cast<float>(repeats) -
         static_cast<float>(cost) / kCostDivisor;
}

struct PathItem {
  std::vector<int> path;
  std::string sentence;
  std::vector<std::string> contents;
  int cost = 0;
};

std::string PathKey(absl::Span<const int> path) {
  std::string key;
  for (const int choice : path) {
    absl::StrAppend(&key, choice, ",");
  }
  return key;
}

PathItem MakePathItem(const converter::Segments& segments,
                      absl::Span<const int> path, absl::string_view history) {
  PathItem item;
  item.path.assign(path.begin(), path.end());
  item.sentence = std::string(history);
  item.contents.reserve(path.size());
  for (size_t i = 0; i < path.size(); ++i) {
    const converter::Candidate& candidate =
        segments.conversion_segment(i).candidate(path[i]);
    absl::StrAppend(&item.sentence, candidate.value);
    item.contents.push_back(ContentValue(candidate));
    item.cost += candidate.cost;
  }
  return item;
}

void AddUniquePath(std::vector<PathItem>* paths,
                   absl::flat_hash_set<std::string>* seen,
                   PathItem item) {
  if (seen->insert(PathKey(item.path)).second) {
    paths->push_back(std::move(item));
  }
}

std::vector<PathItem> CollectCostBeamPaths(
    const converter::Segments& segments,
    const std::vector<std::vector<int>>& choices, absl::string_view history) {
  std::vector<PathItem> beam(1);
  beam[0].sentence = std::string(history);
  for (size_t i = 0; i < choices.size(); ++i) {
    std::vector<PathItem> expanded;
    expanded.reserve(beam.size() * choices[i].size());
    for (const PathItem& item : beam) {
      for (const int choice : choices[i]) {
        const converter::Candidate& candidate =
            segments.conversion_segment(i).candidate(choice);
        PathItem next = item;
        next.path.push_back(choice);
        absl::StrAppend(&next.sentence, candidate.value);
        next.contents.push_back(ContentValue(candidate));
        next.cost += candidate.cost;
        expanded.push_back(std::move(next));
      }
    }
    std::sort(expanded.begin(), expanded.end(),
              [](const PathItem& a, const PathItem& b) {
                return CombinedScore(0.0f, RepeatCount(a.contents), a.cost) >
                       CombinedScore(0.0f, RepeatCount(b.contents), b.cost);
              });
    if (expanded.size() > static_cast<size_t>(kCostBeamWidth)) {
      expanded.resize(static_cast<size_t>(kCostBeamWidth));
    }
    beam = std::move(expanded);
  }
  return beam;
}

std::vector<int> SelectBestCompletePath(
    const converter::Segments& segments,
    const std::vector<std::vector<int>>& choices, absl::string_view history,
    bool enumerate_all, DebertaScorer& scorer) {
  std::vector<PathItem> paths;
  absl::flat_hash_set<std::string> seen;
  const size_t segment_count = choices.size();

  if (enumerate_all) {
    std::vector<int> current(segment_count, 0);
    auto emit_paths = [&](auto&& self, size_t index) -> void {
      if (index == segment_count) {
        AddUniquePath(&paths, &seen,
                      MakePathItem(segments, current, history));
        return;
      }
      for (const int choice : choices[index]) {
        current[index] = choice;
        self(self, index + 1);
      }
    };
    emit_paths(emit_paths, 0);
  } else {
    for (PathItem& item : CollectCostBeamPaths(segments, choices, history)) {
      AddUniquePath(&paths, &seen, std::move(item));
    }
    // Keep Mozc 1-best and one-segment alternatives so a locally cheap
    // correction is not dropped by cost pruning.
    std::vector<int> base(segment_count, 0);
    AddUniquePath(&paths, &seen, MakePathItem(segments, base, history));
    for (size_t i = 0; i < segment_count; ++i) {
      for (const int choice : choices[i]) {
        std::vector<int> path = base;
        path[i] = choice;
        AddUniquePath(&paths, &seen, MakePathItem(segments, path, history));
      }
    }
    if (paths.size() > static_cast<size_t>(kMaxScoredPaths)) {
      std::stable_sort(paths.begin(), paths.end(),
                       [](const PathItem& a, const PathItem& b) {
                         return CombinedScore(0.0f, RepeatCount(a.contents),
                                              a.cost) >
                                CombinedScore(0.0f, RepeatCount(b.contents),
                                              b.cost);
                       });
      paths.resize(static_cast<size_t>(kMaxScoredPaths));
    }
  }

  if (paths.empty()) {
    return {};
  }

  std::vector<std::string> sentences;
  sentences.reserve(paths.size());
  for (const PathItem& item : paths) {
    sentences.push_back(item.sentence);
  }
  const std::vector<std::optional<float>> scores = scorer.ScoreBatch(sentences);
  float best_combined = -1.0e9f;
  int best_index = -1;
  for (size_t p = 0; p < paths.size(); ++p) {
    if (!scores[p].has_value()) {
      continue;
    }
    const float combined = CombinedScore(
        *scores[p], RepeatCount(paths[p].contents), paths[p].cost);
    if (best_index < 0 || combined > best_combined) {
      best_combined = combined;
      best_index = static_cast<int>(p);
    }
  }
  if (best_index < 0) {
    return {};
  }
  return paths[best_index].path;
}

}  // namespace

int DebertaRerankerRewriter::capability(
    const ConversionRequest& request) const {
  if (!IsExplicitConversion(request)) {
    return RewriterInterface::NOT_AVAILABLE;
  }
  return RewriterInterface::CONVERSION;
}

bool DebertaRerankerRewriter::Rewrite(const ConversionRequest& request,
                                      converter::Segments* segments) const {
  if (!IsExplicitConversion(request) || segments == nullptr ||
      segments->conversion_segments_size() == 0) {
    return false;
  }
  // Isolated RTD scores are unreliable for short homophones such as はし/ほん.
  // Keep Mozc ranking unless the sentence has enough context to rescore.
  if (segments->conversion_segments_size() == 1) {
    return false;
  }

  DebertaScorer& scorer = DebertaScorer::GetDefault();
  if (!scorer.EnsureLoaded()) {
    return false;
  }

  const size_t segment_count = segments->conversion_segments_size();
  std::vector<std::vector<int>> choices(segment_count);
  size_t path_count = 1;
  for (size_t i = 0; i < segment_count; ++i) {
    const converter::Segment& segment = segments->conversion_segment(i);
    choices[i].clear();
    if (ShouldSkipSegment(segment)) {
      choices[i].push_back(0);
    } else {
      int best_cost = segment.candidate(0).cost;
      for (size_t k = 1; k < segment.candidates_size(); ++k) {
        best_cost = std::min(best_cost, segment.candidate(k).cost);
      }
      const bool top_has_kanji = HasKanji(segment.candidate(0).value);
      absl::flat_hash_set<std::string> seen_values;
      for (int k = 0; k < static_cast<int>(segment.candidates_size()) &&
                      static_cast<int>(choices[i].size()) <
                          kMaxCandidatesPerSegment;
           ++k) {
        const converter::Candidate& candidate = segment.candidate(k);
        if (candidate.cost > best_cost + kMaxCostGap) {
          continue;
        }
        // Keep kana/emoji/arabic-number variants out of the expensive rerank.
        if (k > 0 && top_has_kanji && !HasKanji(candidate.value)) {
          continue;
        }
        if (k > 0 && top_has_kanji &&
            Util::ContainsScriptType(candidate.value, Util::NUMBER)) {
          continue;
        }
        if (!seen_values.insert(candidate.value).second) {
          continue;
        }
        choices[i].push_back(k);
      }
      if (choices[i].empty()) {
        choices[i].push_back(0);
      }
    }
    path_count *= choices[i].size();
  }

  const std::string history = HistoryText(*segments);
  const std::vector<int> best_path = SelectBestCompletePath(
      *segments, choices, history, path_count <= kFullEnumerationLimit, scorer);
  if (best_path.size() != segment_count) {
    return false;
  }

  for (size_t i = 0; i < segment_count; ++i) {
    converter::Segment* segment = segments->mutable_conversion_segment(i);
    if (best_path[i] != 0) {
      MoveCandidateToFront(segment, best_path[i]);
    }
  }
  for (size_t i = 0; i < segment_count; ++i) {
    converter::Segment* segment = segments->mutable_conversion_segment(i);
    converter::Candidate* top = segment->mutable_candidate(0);
    top->attributes |= converter::Attribute::SUPPLEMENTAL_MODEL;
    // Keep later rewriters from restoring the Mozc 1-best by cost.
    if (segment->candidates_size() > 1) {
      top->cost = std::min(top->cost, segment->candidate(1).cost - 1);
    }
  }
  return true;
}

}  // namespace mozc
