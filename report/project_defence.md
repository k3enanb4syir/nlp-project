# Project Defence: Q&A Preparation

**Team Miguel!** · Does geopolitical news predict USD/IDR?

This file prepares all three of us for the questions after the presentation. It covers the whole project (Tasks 1–3): the idea, why we chose each method, what is new, and how to defend the results. Every number here comes from `results/` and matches the Task 2 and Task 3 reports.

**How to use it:** read sections 1–3 first. Section 7 holds the hard questions, and section 8 lists the weaknesses we should admit openly.

---

## 1. The 30-second answer

> We tested whether global geopolitical news helps predict the USD/IDR exchange rate. We collected five years of GDELT headlines and Bank Indonesia's JISDOR rate, and matched each headline to the next trading day so that the model never sees the future. In Task 2, classical NLP features (sentiment, word lists, TF-IDF) did not beat a simple rates-only model. In Task 3, we replaced sentiment with seven economic "channels" that measure *which* FX mechanism a headline speaks to and *which way* it points. We compared four text encoders through one identical pipeline. The news never gave a gain we could prove on daily direction. For large moves, it showed a consistent positive lean (ahead of the baseline in 92% of bootstrap resamples), but this is not statistically significant. Our contribution is a leakage-free test and a small, interpretable news representation that reacts correctly to real events.

**Never say:** "news predicts the rupiah", "significant improvement", "our model works".
**Do say:** "not statistically distinguishable from the baseline", "a consistent but not significant lean on large moves", "the features react to the right events".

---

## 2. Key numbers to memorise

### Data (Task 1)
| | |
|---|---|
| Study window | 1 Sep 2021 – 1 Sep 2026 |
| Calendar days scraped | 1,827 |
| JISDOR trading days | 1,202 |
| Articles after GDELT theme filter | 926,215 |
| After publisher whitelist, de-duplication, checks | 53,887 (76 publishers) |
| Aligned to a trading day | 53,843 |
| Sessions with news | 1,190 / 1,202 (99.0%), about 45 headlines each |
| Split (train / val / test) | 828 / 177 / 176 sessions |
| Test period | 1 Dec 2025 – 1 Sep 2026 |

### Task 2 (test MCC; 0 = chance)
| Model | Accuracy | MCC |
|---|---|---|
| Majority (always UP) | **0.580** | 0.000 |
| Logistic regression, rates only | 0.568 | 0.053 |
| ARIMA(1,0,1) | 0.557 | 0.071 |
| Persistence | 0.551 | 0.077 |
| XGBoost, rates + news | 0.562 | **0.078** |
| Logistic regression, rates + news | 0.534 | 0.007 |
| Logistic regression, news only | 0.511 | −0.003 |
| Logistic regression + TF-IDF | 0.483 | −0.088 |

### Task 3 (test MCC)
| | Direction | Large move |
|---|---|---|
| A: rates only | 0.032 | 0.010 |
| Text model picked on validation | 0.078 (GloVe) | 0.115 (FastText) |
| Gain vs A [95% CI] | +0.046 [−0.100, +0.204] | +0.105 [−0.042, +0.241] |
| Share of resamples where text is ahead | 72% | 92% |

| Other Task 3 numbers | |
|---|---|
| Features per encoder | 7 channels × 2 + 3 novelty = 17 (FinBERT 21, with its 4 sentiment scores) |
| CIs excluding zero | 1 of 34 in the ablation; 3 of 48 in the horizon test (both about chance) |
| Validation vs test agreement | r = 0.78 for large moves, r = 0.10 for direction |
| Text share of SHAP importance | 52% (direction), 55% (large move) |
| Large-move threshold | 0.34% (75th percentile of training returns) |
| Large-move rate | 25% of training days, 21% of test days |
| Smallest effect 176 test days can detect | about 0.15 MCC |

---

## 3. The concept

**Q: What is the research question?**
Does global geopolitical news help predict movements in the US dollar exchange rate? We test it on USD/IDR, using Bank Indonesia's official JISDOR rate.

**Q: Why USD/IDR?**
- The rupiah is an emerging-market currency, and those react strongly to global risk, US interest rates, oil and capital flows. If geopolitical news moves any currency, it should move this kind.
- JISDOR is an official rate published once per business day at a fixed time (about 10:00 WIB). That gives one clean value per day and an exact cut-off for matching news.
- It is relevant to Indonesia and to UGM.

**Q: Why should news affect an exchange rate at all?**
Through a small number of known economic channels. Conflict and fear push investors into the dollar (risk-off). Higher expected US rates make the dollar more attractive. Dearer oil hurts Indonesia because it imports oil. Tariffs hurt Asian exporters. Capital leaving emerging markets weakens the rupiah. Our Task 3 features are built directly on these seven channels.

**Q: What did you predict, exactly?**
- **Direction:** will USD/IDR go up on the next trading day (yes/no)?
- **Large move (Task 3):** will the absolute move be above 0.34%, which happens on about a quarter of days?

**Q: Why direction and not the exact rate?**
The rate is very persistent, so "tomorrow equals today" already gets a tiny error while saying nothing useful. Direction removes that and asks the real question: does the news tell us which way the rate will move?

**Q: Why add the large-move target in Task 3?**
The literature finds that news predicts the *size* of moves better than their *sign*. A war headline says something will happen, but not always which way the market will react. Our results agree: large moves are where text looked most useful.

---

## 4. Why we chose each method

### Data and alignment (Task 1)

**Q: Why GDELT?**
It covers global news in a consistent, machine-coded format, for free, over many years. Each record includes the headline, themes, tone and the people, organisations and places mentioned.

**Q: Why the GKG files and not the GDELT API?**
The DOC API is heavily rate-limited (2 of 6 requests worked at 12-second spacing). 1,827 day-queries was not feasible. The GKG files are static downloads with no limit, and they are richer. Our first attempt used the Events table, which has no headline text at all.

**Q: Why one snapshot per day at 12:00 UTC?**
All snapshots for five years would be about 875 GB. A fixed time keeps every day comparable, so changes in the features come from the news, not from when we looked. 12:00 UTC is when the European afternoon overlaps the US morning, so FX news is dense.

**Q: Why did you remove 94% of the articles?**
Most of GDELT is small local news that does not move currency markets, and the volume would drown out the outlets that do. We kept 76 established outlets (wire services, financial press, major international and Asia-Pacific media). We chose quality over quantity on purpose.

**Q: Why headlines and not full articles?**
Every record has a headline, but full text is often missing, and scraped bodies are mostly menus and cookie notices. Fetching 926k pages is also not feasible. We care about the mix of views across about 45 headlines per day more than the detail in any one article.

**Q: Explain the alignment rule.**
Each article is matched to the first trading day **strictly after** its publication date. Our snapshot is taken at 19:00 Jakarta time, always after that day's 10:00 fixing. Matching to the same day would let news "predict" a rate that was already published, which is look-ahead bias. It is one line of code: `merge_asof(direction="forward", allow_exact_matches=False)`. Our first Task 1 version got this wrong, and fixing it was a key revision.

### Evaluation design (all tasks)

**Q: Why a chronological split and not random or k-fold?**
A random split leaks the future. Neighbouring days share most of their rolling-window features, and the model would learn future market conditions. We train on 2021–Feb 2025, validate on Mar–Nov 2025 and test on Dec 2025–Sep 2026. The test block is scored only once.

**Q: Why MCC instead of accuracy?**
58% of test days are UP, so always guessing UP gets 0.580 accuracy with zero skill. MCC is 0 for any constant or random guesser, whatever the class balance, so it cannot be gamed. Macro-F1 and ROC-AUC are also reported.

**Q: Why the bootstrap confidence intervals?**
With 176 test days, a gap of 0.02 MCC is noise. We resample the test days 2,000 times and score both models on the same resampled days. That tells us how much the gain could change by chance.

**Q: Why a *block* bootstrap?**
Consecutive days are not independent: volatility clusters and our features use smoothed history. Resampling 10-session blocks (two trading weeks) keeps that dependence. Resampling single days would make the intervals too narrow.

**Q: How do you choose models and settings?**
Everything (model type, hyperparameters, how fast old news fades, and which encoder is "best") is chosen on validation macro-F1. The test set is never used for any choice.

### Task 2 choices

**Q: Why VADER and word lists, and no transformers?**
The Task 2 specification forbade pre-trained embeddings and transformers. VADER is built for short texts. Our Loughran-McDonald-style word lists exist because general sentiment tools mis-score financial words like "liability" or "tightening".

**Q: Why did TF-IDF do worst?**
300 word features against 828 training days is far too many. It learned names specific to the training period that meant nothing in the test period. That lesson shaped Task 3: use fewer, meaningful features.

### Task 3 choices

**Q: What were the lessons from Task 2 that drove Task 3?**
1. More text dimensions made things worse (TF-IDF was the worst model).
2. Sentiment is the wrong dimension for FX. "Fed hikes rates" sounds neutral or negative but is good for the dollar. "War escalates" is negative and *raises* USD/IDR. Positive or negative tone does not tell you which way the currency moves.

**Q: What are the FX channel axes?**
For each of seven channels (dollar, risk, Fed, geopolitics, oil, emerging-market flows, trade), we wrote ten pairs of example headlines. The two halves of a pair describe the same event and differ only in direction, for example "Fed signals more rate hikes ahead" / "Fed signals rate cuts ahead". The "up" side is always the one that should push USD/IDR up by FX theory. From the pairs we get two vectors in embedding space:
- a **topic** vector (the average of all 20), which measures how much a headline is about this channel (*attention*);
- a **direction** vector (the "up" average minus the "down" average), which measures which way it points (*direction*).

Each day, for each channel, we take the five headlines most relevant to the topic and average their two scores. The method follows SemAxis (An et al., 2018).

**Q: Why seven channels, and why these?**
They are the standard ways news reaches an emerging-market currency: global dollar strength, safe-haven demand (risk), US rates (interest-rate differential), conflict, oil (Indonesia is a net oil importer), capital flows into or out of emerging markets, and trade wars that hit Asian exporters. We chose them from theory before looking at any returns.

**Q: Why "minimal pairs"?**
Because both halves describe the same topic, the shared topic cancels when we subtract. Only the direction contrast remains. Without this, the direction vector picks up any up/down wording.

**Q: Why select only the top five headlines per channel?**
Without topic gating, "UPS stock jumps after big profit" was the most dollar-bullish headline in training, and FinBERT's seven channels became almost the same signal (|r| ≈ 0.9). The topic vector decides *which* headlines may speak for a channel, and the direction vector reads *what* they say. Five is about 10% of a 45-headline day. It was fixed in advance, not tuned.

**Q: Why centre the embeddings?**
Contextual models squeeze all vectors into a narrow cone. Two unrelated FinBERT headlines have a cosine of about 0.5. Subtracting the training-period mean vector is the standard fix (Ethayarajh, 2019). We apply it to all four encoders in the same way.

**Q: What is news novelty, and why include it?**
Markets price what they already know, so only *new* information should move them. We measure:
- how different today's headlines are from the previous five sessions;
- how far today's overall news is from a fading memory of recent news (half-life of 2 sessions);
- how much today's headlines focus on one story (concentration).

All three use past sessions only.

**Q: Why four encoders in a 2 × 2 design?**
It separates two questions: does *context* help (static vs contextual), and does *finance-specific training* help (general vs domain)?

| | General-purpose | Domain-specific |
|---|---|---|
| Static | GloVe 300-d (Wikipedia + news, 2014) | FastText 100-d (trained on *our training-period* headlines only) |
| Contextual | SBERT all-mpnet-base-v2 | FinBERT (ProsusAI) |

Only the encoder changes between rows C1–C4. Everything else in the pipeline is identical, so the comparison is fair.

**Q: Why early fusion and late fusion?**
They are the two standard ways to combine two kinds of data (multimodal integration):
- **Early fusion:** put rate and text features side by side and train one model.
- **Gated late fusion:** train a rates model and a text model separately, then combine their outputs with a small meta-model. Its extra weight, the gate, multiplies today's novelty, so the meta-model *can* learn to trust text more on days with unusual news.

**Q: Why logistic regression and XGBoost, not LSTMs or transformers on the rates?**
We have only 828 training days. Deep models would overfit badly; TF-IDF already did. These two families are the same as in Task 2, which keeps the comparison like-for-like. We planned LightGBM but used XGBoost for that reason.

**Q: Why pin library versions?**
We found that a different XGBoost version changed every tree-model result, so we pinned XGBoost 3.4.1 and scikit-learn 1.9.1. All official numbers come from one machine with those versions.

---

## 5. What is new in our work (the novelty)

Do not claim "first ever". Claim these as **our contributions**:

1. **Theory-driven, signed FX channels instead of sentiment.** We do not ask "is this headline positive?" but "which FX mechanism does it speak to, and does it push USD/IDR up or down?". The sign has an economic meaning by design, because the "up" pole is always the USD/IDR-up side.
2. **Topic-gated pooling.** Separating *topic* (what the news is about) from *direction* (which way it points), both from the same anchor pairs, fixed a real failure: without it, the features reacted to any up/down wording.
3. **A controlled encoder comparison.** Four encoders run through one identical pipeline. The finding: a general-purpose sentence model (SBERT) gives more reliable and more distinct axes than a finance-specific model (FinBERT), whose channels overlap and partly re-measure sentiment.
4. **Novelty-aware fusion.** We tested the idea that news matters most when it is *new*, both as features and as a gate in late fusion.
5. **Checking features without returns first.** Before any model, we checked the axes with anchor diagnostics and with three real events (tariffs, SVB, 7 October). The trade channel spiked after "Liberation Day" in all four encoders.
6. **Strict, honest evaluation.** No leakage, one test run, block-bootstrap CIs, all 34 comparisons reported (not only the good ones), and a multi-horizon test for delayed effects.

**Anchor diagnostics (no returns used):**

| Encoder | Leave-one-pair-out accuracy | Split-half r | Mean \|r\| between channels |
|---|---|---|---|
| GloVe | 0.71 | 0.38 | 0.20 |
| FastText | 0.68 | 0.26 | 0.18 |
| FinBERT | 0.78 | 0.61 | **0.44** (channels overlap) |
| SBERT | **0.91** | **0.69** | 0.22 |

Higher accuracy and split-half r are better. Lower overlap between channels is better.

---

## 6. Defending the results

**Q: So does geopolitical news predict USD/IDR?**
Not in a way we can prove. For daily direction, no text model beats the rates-only model with confidence. For large moves, every axes model leans positive, and the picked one is ahead in 92% of resamples, but the 95% interval still includes zero.

**Q: Then what is the contribution? Isn't this a failed project?**
No, for three reasons.
1. Our pipeline is leakage-free at every step (alignment, split, train-only fitting, one test run). If a strong signal existed, it would have shown up. A trustworthy "no strong signal" is a valid result. A pipeline that leaks can report a "signal" that is not real.
2. Daily FX direction is close to random (a martingale). Published news effects on FX are small and unstable. Our result fits that.
3. We built a small, named, testable representation. It reacts to real events, beats raw embeddings with fewer features, and points to where a signal is most likely: large moves.

**Q: Why is large-move prediction more promising than direction?**
- Every axes row (C1–C4) is ahead of A in at least 71% of resamples.
- Validation predicts test for large moves (r = 0.78), so choices made there carry over. For direction (r = 0.10), validation choices are close to random.
- On the 20 days where only the text model was right, the average move was 0.36% and novelty was 0.82. On the 32 days where only the rates model was right, they were 0.19% and 0.68. Text helps on big days with new news.

**Q: Isn't large-move prediction just volatility clustering?**
The rates-only baseline already contains volatility (5, 10 and 21-day) and momentum features. So any text gain is measured *on top of* volatility clustering.

**Q: Did the axes beat raw embeddings?**
Yes, but within noise. For the encoder validation picked, the axes beat a PCA of the raw embeddings on both targets (direction 0.078 vs −0.020; large move 0.115 vs 0.084), using fewer features that all have names.

**Q: Did FinBERT's built-in sentiment do better?**
No. FinBERT sentiment alone (C-fbs) scored −0.009 on direction and 0.056 on large moves, never ahead of the best axes row. This supports our point that sentiment is the wrong dimension.

---

## 7. Hard questions (expect these)

### About the results

**Q: SBERT got 0.144 on direction. Why not report that as your result?**
Validation picked GloVe. Switching to SBERT because it looks best *on test* would use the test set to make a choice, which makes the result look better than it really is. We report it but do not claim it.

**Q: One of your 34 intervals excludes zero (dropping the trade channel, on large moves). Isn't that a finding?**
No. With 34 comparisons at the 95% level, chance alone gives about 1.7 intervals that exclude zero. Seeing 1 is exactly what no effect looks like. We report it, but we do not interpret it.

**Q: Did you correct for multiple comparisons?**
We fixed the two main comparisons in advance (the encoder picked on validation, one per target), so those are the headline results. For everything else, we compare how many intervals exclude zero with how many chance would give: 1 of 34 (about 1.7 expected) and 3 of 48 (about 2.4 expected). Both match chance, so we claim nothing from them.

**Q: In the horizon test, three intervals exclude zero. Isn't that a delayed effect?**
All three are the 5-session cumulative large move, and the baseline caused them. Model A fell to −0.190 MCC on test because it flagged 44% of days as large moves when only 19% were. The text models scored only 0.003–0.047. They "gained" by failing less, not by being good. Overlapping 5-day windows also leave only about 34 independent windows in the test set. We also ran a model-free check (correlating each channel with returns 1–10 sessions later), and it looked like pure noise.

**Q: SHAP says text is 52–55% of the importance. How can it not help?**
SHAP shows how much a model *uses* a feature, not whether that use is *correct*. A tree model can lean heavily on features that do not generalise. The ablation measures whether predictions actually improve, and they do not improve reliably.

**Q: Your gated late fusion was supposed to trust news more on novel days. Did it?**
No. For the encoders we used, the learned gate weight was negative (−0.35 for GloVe on direction, −0.18 for FastText on large moves). So it trusted the text slightly *less* on novel days. Gated late fusion did not beat the baseline, and the gate added nothing reliable. That is an honest negative result for that idea.

**Q: Adding novelty (C5) made direction worse. Why keep it?**
It was a pre-planned test of a reasonable hypothesis. We report it because it failed, not in spite of it. On large moves, C5 (0.101) was close to C2 (0.115), so novelty neither helped nor clearly hurt.

**Q: Why do validation and test disagree so much on direction?**
The direction signal is so weak that noise decides which model looks best on 177 validation days. That is why the encoder picked for direction changes across horizons, and why we trust the large-move results more.

**Q: Do the channels move the rupiah in the direction theory says?**
Not reliably. In the model-free check, train and test correlations agreed in sign only 51% of the time, a coin flip. Most of the stable ones went the *opposite* way from theory (USD-bullish news followed by a stronger rupiah). We report that openly. The axes find the right *topics*, but their link to next-day returns is not stable.

### About the method

**Q: You wrote the anchor headlines yourselves. Isn't that subjective?**
Some judgement is unavoidable, and we limited it in three ways:
1. They were written from FX theory **before** any feature was compared with returns, then frozen. Changing them after seeing results would make them a tuned setting.
2. They are generic (few names, no dates), so they don't encode one historical event.
3. We tested them without returns: leave-one-pair-out accuracy and split-half reliability (SBERT 0.91 and 0.69).

Still to do: a paraphrase check (rewriting the anchors and checking that the features stay the same). It is listed as a limitation.

**Q: Couldn't a pre-trained model "know the future"?**
No. GloVe (2014), FinBERT and SBERT were all trained before our December 2025 test period, and all encoders are frozen (never trained on returns). FastText was trained only on training-period headlines. This is also one reason we did not use a recent large language model: it may have been trained on news from our test period.

**Q: Why not use ChatGPT or another LLM to label each headline?**
1. **Leakage:** a recent LLM may have read about the events and market reactions in our test period.
2. **Reproducibility:** API models change over time, and their outputs vary.
3. **Cost and scale:** 53,843 headlines.
4. **Fair comparison:** the 2 × 2 encoder design answers a clear question; an LLM would add a fifth, uncontrolled factor.

It is a reasonable future step, but only with a model whose training data ends before the test period.

**Q: Why not fine-tune FinBERT on the exchange rate?**
With 828 training days, fine-tuning a 110-million-parameter model on returns would overfit almost immediately. It would also destroy the interpretability of the channels and risk leakage. Keeping encoders frozen was a deliberate choice.

**Q: Why GloVe for direction when it retrieved "Bakery tourism is booming" as trade news?**
Validation picked it, and we follow validation. We show that example *because* it shows GloVe's weakness: its sense of topic is too loose. It also helps explain why the direction results are unstable.

**Q: Why is the geo channel weak in a project about geopolitics?**
After 7 October, geo did rise (up to +2.4 in SBERT), but trade, emerging-markets and oil rose more, so geo ranked only 3rd–6th. Real conflict headlines also mention oil, markets and regions, so they spread across channels. We name this as a limitation. A fix would be more specific geo anchors or separate channels for different conflict types.

**Q: Can embeddings tell "EUR/USD climbs" (dollar weaker) from "dollar climbs"?**
No, and this is a known failure in our files. Embeddings see "dollar" plus "climbs" and do not work out which currency is the subject. Negation is a similar problem ("talks end with no breakthrough"). A rule for currency pairs or a model trained for inference could fix it.

**Q: Why 0.34% for a large move?**
It is the 75th percentile of absolute daily returns in the **training** data, so about a quarter of days count as large. It is fixed on training data only, so it never sees validation or test.

**Q: Why top-5 headlines and a 2-session novelty half-life? Did you tune them?**
Both were fixed in advance and never tuned. Besides the model settings, the text settings we tuned on validation were how fast channel scores fade across days (0, 1, 2, 3 or 5 sessions), and, for the raw-embedding control only, how many PCA components to keep. Nothing was tuned on test.

**Q: Is GDELT reliable?**
It is machine-coded and noisy. That is why we use only its headlines and themes, keep only 76 established outlets, remove duplicates and syndicated copies, and drop non-English and very short titles.

### About the data and scope

**Q: Isn't 176 test days too few?**
Yes, and we say so. With 176 days we can only detect effects above about 0.15 MCC. Smaller real effects would be hidden by noise. A longer test period, or rolling (walk-forward) evaluation over several periods, is the main next step.

**Q: Why not use more data to train?**
Our window is five years, and the test period must come last to avoid leakage. Moving the split would shrink either training or testing. Rolling evaluation would use the data better, and we list it as future work.

**Q: Bank Indonesia intervenes in the rupiah. Could that hide news effects?**
Possibly. Bank Indonesia actively smooths rupiah volatility, which could dampen how much any news moves the daily fixing. We did not model interventions, so this is a hypothesis, not a finding. It is a good reason to also test a freely floating currency.

**Q: Why only English news? Indonesian news might matter more.**
GDELT's coverage and our NLP tools are strongest in English, and global geopolitical news is mostly reported in English. Indonesian-language sources (for example Antara or Kompas) are a good extension, especially for local policy news.

**Q: One snapshot per day means you miss news. Does that matter?**
It means about 45 headlines per session rather than everything. It is a consistent sample, not a full record, so a major story that broke and faded outside our window could be missed. That is a listed limitation, and intraday data would fix it.

**Q: Could this be used for trading?**
No. Our best gains are below 0.15 MCC, they are not statistically reliable, and we did not model transaction costs. This is a research question about whether a signal exists, not a trading system.

---

## 8. Weaknesses to admit openly

Admitting these first makes us look careful, not weak. Name the weakness, then name the fix.

| Weakness | What we would do next |
|---|---|
| Only 176 test sessions (can detect only effects above about 0.15 MCC) | Longer test period; rolling evaluation |
| One news snapshot per day | Several snapshots or full-day collection |
| Headlines only | Add lead paragraphs where available |
| Anchors written by hand | Paraphrase robustness check (planned, not done yet) |
| Geo channel is weak | More specific conflict anchors |
| Encoder choice for direction is unstable | Make large moves the main target |
| Channel signs do not match theory in returns | Test channel by channel on a longer period |
| Embeddings miss currency-pair direction and negation | Rules for currency pairs, or an inference model |
| English sources only | Add Indonesian-language outlets |

---

## 9. If they compare the slides with the reports

- **Slide 3 (Task 2 table):** three rows show old numbers from before we fixed two news features (commit `71ac490`). The current values are: combined logistic regression 0.534 accuracy / 0.007 MCC, news-only 0.511 / −0.003, TF-IDF 0.483 / −0.088. The conclusion does not change, because none of them beat the majority baseline.
- **Slides 7 and 9 (late fusion):** "text trusted more on days with new news" was our hypothesis. The fitted gate went the other way (see section 7).

---

## 10. Who to point to in the code

| Question about | File |
|---|---|
| Data collection | `src/news_scraper.py`, `src/bi_scraper.py` |
| Cleaning and alignment | `src/preprocessing.py` |
| Task 2 features and models | `src/features.py`, `src/models.py` |
| Encoders | `src/embeddings.py` |
| Anchor headlines | `src/anchors.py` |
| Channel axes and novelty | `src/semantic_axes.py` |
| Early and late fusion | `src/fusion.py` |
| Ablation and bootstrap | `src/ablation.py`, `notebook/03_ablation.ipynb` |
| SHAP, events, error table | `src/analysis.py`, `notebook/04_feature_analysis.ipynb` |
| Longer horizons | `src/horizon_experiment.py` |

Repository: https://github.com/k3enanb4syir/nlp-project

**References to name if asked:** An, Kwak & Ahn (2018), SemAxis; Arora, Liang & Ma (2017), SIF weighting; Reimers & Gurevych (2019), Sentence-BERT; Araci (2019), FinBERT; Ethayarajh (2019), anisotropy of contextual embeddings; Loughran & McDonald (2011), financial word lists.
