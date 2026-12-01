# Task 4 deck: edit plan

**Deck:** `Task4_PPT_Team-Miguel` (21 slides now, UGM template)
**Goal:** a 14-slide main deck plus backup slides. The class allows 7 minutes of talk and 10 minutes of Q&A, and the brief says most of the time should go to Feature Exploration & Insights.

## What you need before starting

1. **The editable deck, not the PDF.** In Google Slides: File → Download → Microsoft PowerPoint (.pptx). A PDF cannot be edited without losing the template.
2. **Five figures** from `report/figures/` in the repo:
   - `task4_data_pipeline.png`
   - `task4_map.png`
   - `task4_shap.png`
   - `task4_errors.png`
   - `task4_forest.png`

## Style rules (follow on every slide)

- **Never build a slide from a blank layout.** Every new slide is a **duplicate of the existing slide named in "Base"**, with its text replaced. This keeps the title style (the navy square left of the title), the navy header/callout bars, the numbered navy circles, the table style, the watermark, the footer and the page number.
- **Do not change** fonts, font sizes, colours, the footer or the position of the title.
- **When text does not fit**, shorten the wording first. Shrink the font only as a last resort, and by no more than 2 pt.
- **Copy all numbers exactly as written here.** Use the real minus sign "−" for negative numbers, as the deck already does.
- **Images** go inside the white content area, above the footer. Keep their aspect ratio and do not crop them.
- **Bold** only what is bolded here.

---

## Final order

| New # | Slide | Base (duplicate this existing slide) | Action |
|---|---|---|---|
| 1 | Title | 1 | edit text |
| 2 | Question, Hypothesis & Targets | 4 | rewrite |
| 3 | Data & Filtering | 12 (diagram layout) | new content |
| 4 | Seven FX Channels | 7 | edit |
| 5 | Multimodal Architecture | 12 | edit side text |
| 6 | Results & Ablation | 14 | rewrite table |
| 7 | Insight 1: Do the Axes Measure What We Claim? | 9 | keep, retitle |
| 8 | Insight 2: Do the Channels React to Real Events? | 15 | fix table text |
| 9 | Insight 3: Where Do Large-Move Days Sit? | 12 (image layout) | new |
| 10 | Insight 4: What the Models Used | 16 | add image, trim text |
| 11 | Final Verdict | 19 | rewrite |
| 12 | Error Analysis: Where the Model Fails | 12 (image layout) | new |
| 13 | Recommendations & Limitations | 17 | rewrite |
| 14 | Thank You | 21 | keep |
| B1–B6 | Backup slides (after Thank You) | see below | |

**Delete these old slides:**
- 3 and 11 (merged into new 2)
- 10 (replaced by new 3)
- 13 (merged into new 6)
- 18 (conclusion, covered by the verdict and recommendations)
- 20 (merged into new 13)

Old 2, 5, 6 and 8 become backups B1–B4.

---

## Slide-by-slide

### 1. Title (base: 1)
- Title: **Hypothesis Testing, Error Analysis & Final Report**
- Keep the rest as it is: "Does geopolitical news predict USD/IDR?", "Natural Language Processing Project" and the member list.

### 2. Question, Hypothesis & Targets (base: 4)

**Header callout:**
> **Core question:** Can geopolitical news improve USD/IDR prediction compared with historical exchange-rate data alone?

**Circle 1, "Hypothesis":**
- **H0:** adding news features does not improve MCC over the rates-only baseline.
- **H1:** adding news features improves MCC over the rates-only baseline.
- Tested once on 176 held-out trading sessions. Pass mark: p < 0.025 (one-sided 0.05, split across two tests).

**Circle 2, "Two targets":**
- **Direction:** will USD/IDR go up on the next trading day?
- **Large move:** will it move more than 0.34%? That is the top quarter of training days; the threshold is set on training data only.
- Why two targets: news may tell us *when* a big move is coming, even if not *which way*.

**Bottom rounded box** (same style as the bottom box on old slide 5):
> **Short answer: Disproven.** News gives no significant gain. Large moves show a consistent but non-significant lean.

### 3. Data & Filtering (base: 12; keep its header bar, replace the diagram)

- **Header bar:** "Same rules in every task: split by time, choose on validation, test once."
- **Image:** `task4_data_pipeline.png` in the diagram area, about 65% of the slide width.

**Side text, on the right where old 12's "Early fusion / Gated late fusion" text sits:**
- **Source:** GDELT news, one snapshot a day at 19:00 WIB, Sep 2021 – Sep 2026.
- **Filter:** FX, monetary, oil, trade and conflict themes → 926,215 articles.
- **Clean:** 76 established publishers, de-duplicated, English only → 53,887 headlines.
- **Align:** each headline goes to the first trading day *after* it was published, so news never "predicts" a rate that was already out.

### 4. Seven FX Channels (base: 7)

**Header callout:**
> Sentiment is the wrong dimension: "Fed signals more hikes" sounds negative but strengthens the dollar. So we measure **which economic channel** a headline speaks to and **which way** it pushes USD/IDR.

**Left side, "How does it work?":**
- 10 pairs of example headlines per channel with opposite effects: "Fed signals more rate hikes ahead" (USD/IDR up) vs "Fed signals rate cuts ahead" (down).
- The pairs give a **topic** vector (what the news is about) and a **direction** vector (which way it points).
- Each day: the 5 headlines most relevant to each channel are scored for **attention** and **direction**.
- Plus 3 **novelty** scores (how new today's news is compared with recent days).

**Final Output:** keep "7 channels × 2 scores + 3 news novelty measures = **17 features per encoder**."

**Right side:** keep the channel table unchanged.

### 5. Multimodal Architecture (base: 12)

Keep the header bar and the diagram. Replace the right-hand text with:
- **Baseline:** time-series branch only (16 rate features, XGBoost = Model A).
- **Text branch:** run once per encoder: GloVe, FastText (static); FinBERT, SBERT (transformer). All frozen.
- **Early fusion:** one model sees rate and text features together.
- **Gated late fusion:** separate rate and text models; a novelty gate was meant to trust news more on new-news days.
- **Result:** the learned gate came out negative, so the model trusted news slightly *less* on those days.

### 6. Results & Ablation (base: 14)

**Title:** "Results & Ablation" (remove "(improved?)").

**Replace the table** with this one (4 columns). Bold the two cells marked †, and add the † note under the table.

| Model | Type | Direction MCC | Large-Move MCC |
|---|---|---|---|
| Persistence | Time-series | 0.077 | — |
| ARIMA(1,0,1) | Time-series | 0.071 | — |
| A: Rates only (XGBoost) | Time-series baseline | 0.032 | 0.010 |
| B: + Task 2 lexicons | Lexicon | 0.078 | 0.079 |
| C1: GloVe | Static | **0.078 †** | 0.050 |
| C2: FastText | Static | −0.022 | **0.115 †** |
| C3: FinBERT | Transformer | 0.008 | 0.053 |
| C4: SBERT | Transformer | 0.144 | 0.060 |

Note under the table: "† = chosen on validation (used for the hypothesis test). MCC: 0 = no skill."

**Key Findings** (replace the existing bullets):
- The chosen direction model (0.078) only ties persistence (0.077); no news model beats the time-series baselines reliably.
- SBERT scored highest on direction (0.144), but validation chose GloVe, so we do not claim it.
- Large moves look most promising: all 17 large-move rows score above A, but only 1 of 34 intervals excludes zero, about what chance alone gives.
- Predicting 3, 5 or 7 sessions ahead shows no delayed effect.

### 7. Insight 1: Do the Axes Measure What We Claim? (base: 9)

Change only the title, to "Insight 1: Do the Axes Measure What We Claim?". All numbers on this slide are correct.

### 8. Insight 2: Do the Channels React to Real Events? (base: 15)

Retitle "Insight 2: Do the Channels React to Real Events?". In the table, replace the "Observed Channel Response" cells with:

| Real-World Event | Observed Channel Response |
|---|---|
| April 2025 US Tariffs | Trade spikes up to +7.5 (SBERT) and ranks 1st in all four encoders |
| Silicon Valley Bank Collapse | Risk rises to about +2 (1st in GloVe and FinBERT, 2nd in SBERT, 4th in FastText) |
| October 7 Attack | Geo rises (+2.4 in SBERT), but oil and EM rise more, so geo ranks only 3rd–6th: our weakest channel |

Keep the charts, the legend bullets and the bottom paragraph.

### 9. Insight 3: Where Do Large-Move Days Sit? (base: 12, image layout)

- **Header bar:** "Embedding map: SBERT headlines on the two main directions of variation; orange = large-move days, arrows = the seven channels."
- **Image:** `task4_map.png` on the left, about 50% of the slide width.

**Right side:**
- Large-move days do **not** form their own region; they mix with normal days. No single direction in headline space separates big days from quiet ones.
- Each channel arrow lies mostly **outside** this plane (only 3–13% of its length is in it), so the channels measure something the main topics do not.
- But news helps on big days with new news. On the 20 large-move days only the news model got right, the average move was 0.36% and novelty 0.82. On the 32 days only the rates model got right, they were 0.19% and 0.68.

### 10. Insight 4: What the Models Used (base: 16)

- **Image:** `task4_shap.png` across the top half of the slide.
- **Remove** the bullet about the 20/32 days (it moved to slide 9) and the bullet about validation agreement.
- **Keep these bullets:**
  - News features carry 52% (direction) and 55% (large move) of SHAP importance.
  - Most-used news feature: novelty, 2nd of all 33 features for both targets. Next: the trade, oil and EM channels.
- **Keep** the "Retrieved Headlines" block (on topic: "Strait of Hormuz tensions flare"; off topic: "'Bakery tourism' is booming").
- **Keep** the bottom callout: "The models lean on the text heavily, but that does not become a reliable gain."
- If space is tight, put the retrieved headlines in a box on the right of the image.

### 11. Final Verdict (base: 19)

**Title:** "Final Verdict".

**Circle 1, "Results":** replace the H0/H1 text (it is now on slide 2) with this table:

| Target | Baseline MCC | News MCC | Gain [95% CI] | p |
|---|---|---|---|---|
| Direction (GloVe) | 0.032 | 0.078 | +0.046 [−0.100, +0.204] | 0.28 |
| Large move (FastText) | 0.010 | 0.115 | +0.105 [−0.042, +0.241] | 0.079 |

Fix the header typos ("Prediction ztarget" and "Baselin e") by using the headers above.

**Circle 2, "Final Verdict: Disproven":**
- Both news models score above the baseline, but neither passes the p < 0.025 mark.
- Both 95% intervals include zero.
- No delayed effect at 3, 5 or 7 sessions (3 of 48 intervals exclude zero, the rate chance gives).

**Key Takeaway:** News shows a consistent but non-significant lean on large moves; there is not enough evidence that it improves prediction.

**Note (keep italic):** *Strictly, we fail to reject H0: with 176 test days we can only detect gains of about 0.15 MCC or more.*

### 12. Error Analysis: Where the Model Fails (base: 12, image layout)

- **Header bar:** "Test period: the rupiah weakened from 16,668 to a peak of 18,171 (8 June 2026) during the US–Israel war on Iran, then recovered after Bank Indonesia raised rates."
- **Image:** `task4_errors.png` on the left, about 55% of the slide width.

**Right side, four bullets:**
- **One-sided:** on large-move days the model called 15 of 18 rupiah sell-offs, but only **2 of 19 rallies**.
- **Missed the turn:** after the 8 June peak both models predicted UP on about 80% of days, while only 45% were UP (accuracy fell to 0.43–0.47).
- **Domestic blind spot:** the turn followed Bank Indonesia's rate hikes (9 and 18 June). Only 81 of 5,787 test headlines (1.4%) mention Indonesia. On 15 June (−1.13%, the largest move) both models said UP.
- **Old stories:** on 12 May and 28 July ("Hormuz will stay closed") the large move was missed, because the news looked like old news (low novelty).

### 13. Recommendations & Limitations (base: 17)

**Circle 1, "Recommendations":** a 2-column table, "Fix" and "Error it targets".

| Fix | Error it targets |
|---|---|
| Add Indonesian-language news and a Bank Indonesia policy channel | Domestic blind spot (June turn) |
| Make large moves the main target; ignore moves under 0.10% for direction | News tells *when*, not *which way* |
| Walk-forward evaluation over several years | 176 test days only detect gains ≥ 0.15 MCC |
| Score escalation within a story | "Hormuz remains closed" looked like old news |

**Circle 2, "Limitations"** (short bullets):
- 176 test sessions only.
- One news snapshot a day; headlines only; English, global publishers.
- Hand-written anchor headlines.
- Validation period (tariffs) differs from test period (war, oil).
- No model of Bank Indonesia policy or intervention.

### 14. Thank You (base: 21)

Keep as it is.

---

## Backup slides (after Thank You; add "Backup: " to each title)

**B1. Lessons from Task 2** (old slide 2). Fix three outdated rows and add two XGBoost rows. The final table:

| Model | Accuracy | MCC |
|---|---|---|
| Majority | **0.580** | 0 |
| Logistic Regression: Rates | 0.568 | 0.053 |
| ARIMA | 0.557 | 0.071 |
| Persistence | 0.551 | 0.077 |
| XGBoost: Rates (Model A) | 0.551 | 0.032 |
| XGBoost: Rates + News | 0.562 | **0.078** |
| Combined Logistic Regression | 0.534 | 0.007 |
| News Logistic Regression | 0.511 | −0.003 |
| TF-IDF Logistic Regression | 0.483 | −0.088 |

Also change bullet 3 to: "A headline's tone does not say which way the currency moves."

**B2. Text Representation & Encoders** (old slide 5). Fix the typo "trained-period headlines only" → "training-period headlines only".

**B3. News Novelty** (old slide 6). Replace the last line, "This also explains why Task 3 uses novelty in its Late Fusion approach.", with: "We tested this as a gate in late fusion: the learned gate came out negative, so novelty did not help."

**B4. How do we build the Seven FX Channels?** (old slide 8). Change "Fed signals rate cut ahead" → "Fed signals rate cuts ahead", to match slide 4.

**B5. Ablation: every row** (base: 9).
- Header bar: "ΔMCC vs Model A with 95% block-bootstrap intervals; blue = the row chosen on validation."
- Image: `task4_forest.png`, full width.
- No other text.

**B6. Major misprediction dates** (base: 17, table layout). A 4-column table:

| Date | USD/IDR move | What the models said | Why |
|---|---|---|---|
| 15 Jun 2026 | −1.13% (largest) | Both said UP (wrong); large move flagged (right) | Rally after BI's 9 June hike; only 2 relevant headlines of 37 |
| 8 Jun 2026 | +0.73% (peak) | Large-move model missed it | 44 weekend headlines, none on Indonesia, the Fed or oil |
| 29 Jun 2026 | −0.59% | Both said UP; most confident error (p = 0.73) | War escalation still reads USD-up, but rupiah strengthened after the rate hikes |
| 10 Mar 2026 | −0.56% | Both said UP; large move flagged | Second week of the war: news knew a big day, not which way |

---

## Final checks
- The main deck has 14 slides; backups come after Thank You.
- No slide still says "Task 3" in its title.
- "(improved?)", "ztarget" and "Baselin e" are gone.
- Slides 6 and 11 show the same numbers (0.032, 0.078, 0.010, 0.115).
- Page numbers run in order.
