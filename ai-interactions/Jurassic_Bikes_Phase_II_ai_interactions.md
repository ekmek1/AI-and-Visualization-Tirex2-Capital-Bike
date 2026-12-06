# AI interactions - Phase II

We used Gemini first, for the Phase II plan, the first implementation and the refactor. We then used OpenCode with DeepSeek V4.1 Flash to audit the code, falsify the main claims and rebuild the measurements and the article. The interaction order in this file follows that history: Gemini first, then OpenCode.

This is a curated record based on the Gemini exports and one OpenCode session with 82 user turns. It is not a transcript. It keeps the prompts that changed a decision or exposed a failure, a selected part of the answer, and what we did with it. It is meant to show how AI suggestions actually entered the analysis, not to reproduce every tool call.

## 1. What changed

AI gave us a much wider first draft than we could have built by hand. It helped us get inside the model, run many more experiments than we could have managed alone, and turn the results into an interactive article. It also gave us a very confident explanation that was wrong in four places: it said the model's 32-hour chunks were hiding short rain, blamed the boundaries between chunks for the errors, got the Monday-morning error backwards, and invented eleven behavioural groups that were not really there.

The turning point was not the generation. It was asking a second AI session to check the first one. That audit found tables and code paths that had produced no measurements, and rebuilt the analysis around saved results. We had to throw away four of the main explanations and rewrite two others. The final project makes narrower claims, but they are much easier to defend.

We did use AI to broaden the work: more data, more experiments, a richer interface. The human-only Phase II pair worked smaller, with 30 examples and two simple plots. The comparison is in the separate reflection.

## 2. Timeline

| Stage | Tool | What happened | What we kept |
|---|---|---|---|
| Plan | Gemini | A broad list of possible experiments and views. | The useful ideas, kept as hypotheses rather than a build order. |
| First build | Gemini | A working pipeline, faster runs and a large set of saved forecasts. | The data and the basic structure. |
| Technical debugging | Gemini | An attempt to measure which inputs matter by tracing small changes through the model failed repeatedly; the fallback was still described with the old name. | Nothing from the method. It was replaced later by simpler interventions. |
| Visuals | Gemini | A polished new figure set, but some numbers were typed in rather than measured. | A few design ideas; not the results. |
| Refactor | Gemini | A cleaner modular structure and a separate web portal. | The structure. The portal and the unsupported claims were dropped. |
| Audit and rebuild | OpenCode / DeepSeek | A full audit found fake tables, dead code and measurements that had never run; the analysis was rebuilt. | The measurement-first approach. |
| Article | OpenCode / DeepSeek | A self-contained interactive article and linked views of the model's internals. | The final article and interaction. |
| Final check | OpenCode / DeepSeek | A figure-by-figure and number-by-number audit, followed by a clean package rebuild. | The corrected figures and the reproducible package. |

## 3. Prompt log

### 3.1 Gemini: plan, implementation and refactor

#### G1. The Phase II plan

**Prompt (abridged):**

> Create a detailed plan on how to implement Phase II for the AI-aided pair: what to investigate, key visualizations, and which techniques to use.

**Answer (selected):** A broad plan with seven techniques (gradient saliency, latent geometry, attention, probes, Shapley, patching, spectral response), eight dashboard views, four "new discoveries" (patch aliasing, attention starvation, reverse-xLSTM waves, multi-target co-forecasting) and a staged roadmap.

**Decision:** **Modified.** The menu was useful, but it was treated as a list of hypotheses, not a build order.

**Effect:** It gave the project breadth. The latent-geometry, probe and attention ideas survived in modified form. Gradient saliency, patch aliasing and most of the "new discoveries" did not.

#### G2. "Add something completely new"

**Prompt (abridged):**

> I also want you to add something completely new that wasn't found in Phase I but could make for great visualizations. ... I don't want you to implement Phase II yet.

**Answer (selected):** Four new investigations: patch aliasing, attention starvation, reverse-xLSTM waves and multi-target co-forecasting. The plan-only constraint was respected.

**Decision:** **Modified, then mostly rejected.** They became hypotheses; the patch-aliasing and attention-starvation versions did not survive measurement.

**Effect:** A useful warning. The request for novelty produced stories before it produced evidence.

#### G3. Implement the first GPU pipeline

**Prompt (abridged):**

> Implement Phase II as the AI-aided pair. Start with the first part. You do not have to use the Phase I code exactly, and you should optimize it to work faster on an NVIDIA GPU.

**Answer (selected):** A batched GPU pipeline with all nine quantiles, a multi-configuration forecast bank, pre-allocated arrays and a stratified manifest.

**Decision:** **Accepted with fixes.** The batching and the quantile export were real contributions.

**Effect:** This created the data bank that later made the audit possible. The same implementation also contained the gradient, attention and advanced-techniques layers that later failed.

#### G4. The gradient chain

**Prompt (abridged):**

> This produces an error: `element 0 of tensors does not require grad and does not have a grad_fn`. Only give me the functions that need changing. Then: `'nullcontext' object is not callable`; then a TorchDynamo context-manager error.

**Answer (selected):** The AI tried to bypass the model's internal no-grad wrapper, replaced it with `nullcontext`, disabled TorchDynamo, and eventually fell back to finite differences.

**Decision:** **Rejected as evidence.** The displayed values were not input gradients.

**Effect:** The gradient path never produced valid gradients. It was replaced by occlusion and patching. The episode became the clearest example of an AI "fix" that changes the method while keeping the old label.

#### G5. Explorable explanations

**Prompt (full):**

> Now I also want you to add some explorable explanations similar to distill.pub or visxai.io. Really think a while on how to do this. It should give some deep insights.

**Answer (selected):** A Distill-style essay with four micro-simulations.

**Decision:** **Modified.** Some design ideas survived; much of the implementation was hard-coded.

**Effect:** It moved the project toward a reader-facing article, but also showed that "interactive" can mean a static formula behind a slider.

#### G6. "Reevaluate everything"

**Prompt (abridged):**

> I am very unhappy with the current visualizations and findings. Reevaluate everything and create stunning and very insightful visualizations. You can ignore the implementation plan; just use it for information.

**Answer (selected):** The old figures were correctly criticized for ignoring artifacts and using synthetic data. The replacement was a new seven-figure suite with three "hidden laws" and a cross-technique table.

**Decision:** **Critique accepted; replacement rejected.** The replacement repeated the same failure at a higher level: hard-coded arrays, synthetic curves and unsupported mechanisms.

**Effect:** It proved that an AI can identify a bad visualization and then produce a more polished version of the same mistake.

#### G7. Add Shapley and causal patching

**Prompt (abridged):**

> Continue making the storytelling better. Make it more interactive and intuitive. Add new techniques like Shapley or anything else that makes for incredible findings.

**Answer (selected):** Shapley, activation patching and spectral transfer were added, together with a cross-technique table and a causal "brain surgery" lab.

**Decision:** **Rejected as results.** The tables and recovery percentages were fixed coefficients, not model interventions.

**Effect:** The ideas were right; the numbers were not. OpenCode later rebuilt Shapley exactly over all 16 coalitions and patching as a real state graft.

#### G8. Refactor the notebook

**Prompt (abridged):**

> This was my Jupyter code, but I want to turn it into Python scripts that work standalone. The current script relies on previously generated artifacts; update it so it produces everything itself.

**Answer (selected):** A modular split into a core pipeline and a visualization layer, with several arithmetic fixes and a multi-page portal.

**Decision:** **Accepted as scaffolding, rejected as results.** The split and some fixes were useful; the advanced-techniques layer and portal later failed the audit.

**Effect:** It created the codebase that OpenCode audited. The refactor made the project easier to run and easier to inspect, but it did not make the claims true.

### 3.2 OpenCode / DeepSeek: audit, rebuild and article

#### O1. Audit the Phase II code and test E-means

**Prompt (abridged):**

> I added the Phase II code. Go over it and suggest improvements and other interesting things we could do. Since we are now the AI-aided pair, make this as good as possible. Also try E-means instead of k-means as a test.

**Answer (selected):** The audit found three hand-written result tables, a dead advanced-techniques function, pseudo-attention computed from normalized embeddings, a wrong token slice and a confounded context/patch design. It proposed a measurement-first pipeline and a real EM/GMM comparison.

**Decision:** **Accepted.** This was the pivot. (E-means was later removed as this didn't add anything informative)

**Effect:** Every figure input was compared with an artifact; four headline claims were falsified; the pipeline was rebuilt around measurements. The E-means comparison became a negative result: the clusters did not recover the failure labels. It was later removed from the article because it distracted from the TiRex-only story.

#### O2. A Distill-style article

**Prompt (full):**

> Now I want you to create an even more advanced version similar to distill.pub or some of the visxai.io submissions.

**Answer (selected):** A self-contained scrollytelling article with per-head attention, linked evidence and a measurement-backed narrative.

**Decision:** **Accepted.**

**Effect:** This became the main deliverable. It also raised the bar for verification: every chart in the article now had to be tied to an artifact.

#### O3. Check the context claim and open the model

**Prompt (abridged):**

> Check if there is really an identical context length, since TiRex-2 should support a longer context. Also add interesting visualization techniques from the interpretable-ML book and visualize the internals of the xLSTM blocks.

**Answer (selected):** A context audit, PDP/ICE/Shapley stages and a direct readout of the mLSTM/sLSTM cells.

**Decision:** **Accepted and refined.**

**Effect:** The context claim was corrected: 2,048 steps is the public default, not a hard limit. The IML stages and the local cell readout produced some of the strongest final evidence.

#### O4. Use the xLSTM cells locally

**Prompt (full):**

> Don't use xLSTM via the API. Use it locally.

**Answer (selected):** The cells were called directly; the reconstruction matched the API exactly. mLSTM forget gates were 0.91-0.99, sLSTM 0.47-0.50.

**Decision:** **Accepted.**

**Effect:** The old memory story was inverted: the long memory lives in the mLSTM, while the sLSTM resets in about 62 hours.

#### O5. Make the article martini-glass interactive

**Prompt (abridged):**

> Make it even more interactive, where the user can drill down and explore deeper, similar to a martini-glass structure. Visualize the xLSTM blocks the way they are usually shown in papers: block after block, with information flow and active/inactive cells.

**Answer (selected):** A 25-window drill-down explorer and a paper-style 12-block stack, linked to the forecast and detail view.

**Decision:** **Accepted.**

**Effect:** The interaction became a real part of the argument: the reader can move from a window to a block to a token. It also added a new surface for visual bugs.

#### O6. Find new insights

**Prompt (full):**

> After finishing this, go over the task again from the beginning and try to find completely new but very interesting insights.

**Answer (selected):** The fresh pass found the holiday split, calendar R² 0.59, width-demand r = 0.84, residual autocorrelation 0.73-0.81 and impossible negative quantiles.

**Decision:** **Accepted.**

**Effect:** These became new article sections. One answer still carried an older r value; the final artifact check corrected it.

#### O7. Make the article reader-driven

**Prompt (full):**

> Both of the blogs are way too author driven. But I want them to be way more reader driven.

**Answer (selected):** A reader board, commit-before-reveal, evidence focus mode, a local notebook and story versions.

**Decision:** **Accepted.**

**Effect:** The reader could choose a route and compare a committed guess with the measured answer. The author's route stayed available as a fallback.

#### O8. Make the story whole from Phase I

**Prompt (abridged):**

> Make versions that use the Phase I findings to make the story whole. Go from the black box, where we noticed error patterns, to the internal investigation.

**Answer (selected):** A multi-act story that links Phase I symptoms to Phase II mechanisms.

**Decision:** **Accepted; later refined** into a Phase I-first ordering.

**Effect:** The article no longer opened with model internals. It opened with the observable errors that motivated them.

#### O9. Recheck the context claim, then remove the section

**Prompt (abridged):**

> Recheck the ~85-day hard limit; this should be longer. ... Now this section is effectively irrelevant, so remove it.

**Answer (selected):** The AI found that 2,048 is the public default, not a hard limit; the 8,192-step long-context mode gives 341.3 days and changes the forecast. The section was then removed.

**Decision:** **Accepted and refined.**

**Effect:** The article no longer claims a hard limit. The correction was kept in the audit trail, but the section was cut because it did not explain a Phase I failure.

#### O10. Focus on internal evidence and fix the figures

**Prompt (abridged):**

> Storytelling is important, but the focus should still be on the visualizations. Design them for Phase II around the internal representations and make clear why the model failed in Phase I. Only use the hourly dataset. ... Figure 1 never shows the year; Figure 2 adds no value; Figure 3 is unclear; ... redo the figure set.

**Answer (selected):** A failure-to-mechanism map, knows-vs-uses probes, paired patching, routing-vs-attribution attention, a layer profile and IML. Later: years in Figure 1, the token grid removed, rain/patching/layer/state/shock/attention/PDP figures rebuilt, E-means removed.

**Decision:** **Accepted.** This was a major visual redesign.

**Effect:** The article thesis sharpened from "the model is wrong" to "representation is not utilisation". It also created the final 15-figure structure.

#### O11. Put Phase I back into the article

**Prompt (abridged):**

> Add key visualizations from Phase I to the article. You can completely rework them so they fit. The article should start with the Phase I findings and visualizations.

**Answer (selected):** The Phase I figures were rebuilt from the same 55,440-forecast bank: hourly demand, WAPE, MAE, coverage, error regimes and calibration. The article was reordered and renumbered so the black-box evidence comes first.

**Decision:** **Accepted.**

**Effect:** The final narrative starts with what the model gets wrong and only then opens the model. It also fixed the earlier imbalance where the article began with internals.

#### O12. Check the Shapley baseline

**Prompt (full):**

> Check if the Shapley values are correct. Also, should there be an expected value?

**Answer (selected):** The exact values passed an efficiency check: the four contributions sum to the change from the neutralised baseline. The figure starts at the all-branches-neutralised value, not the standard SHAP expected value. The caption was clarified; the decomposition was kept.

**Decision:** **Modified and clarified.**

**Effect:** The Shapley figure no longer implied a standard SHAP base. The aggregate shares and the single-window waterfall are now explicitly two different objects.

#### O13. The rain curve is still linear

**Prompt (abridged):**

> Does demand really fall linearly when it rains? Replace Figure 2 with the correct lines. Why is the line still linear?

**Answer (selected):** The AI admitted the line was a linear fixed-effects extrapolation, not a measured dose-response. It replaced it with an adjusted, binned curve with confidence intervals and no fitted line; the high-rain bins were shown as sparse.

**Decision:** **Accepted.**

**Effect:** This corrected one of the article's central claims. The final comparison uses the well-sampled 1-10 mm/h range and reports 100-160x, not a linear slope extrapolated to 20 mm/h.

#### O14. Figure 1 has a horizontal line

**Prompt (full):**

> Also, for the Figure 1 plot there is always one horizontal line which I don't understand.

**Answer (selected):** A malformed SVG interval path had dropped an `L` command and inserted a stray point; the path was rebuilt.

**Decision:** **Accepted.**

**Effect:** The bug was fixed. It also showed that "no console errors and no overflow" is not a visual check.

#### O15. Final polish and a self-contained reader

**Prompt (full):**

> Now also make one final polish of the article. Then remove mentions of the background files, since the reader won't have access to them. The reader shouldn't need anything else except the article.

**Answer (selected):** Artifact/CSV/script references were removed, the ledger became Claim/Verdict/Measurement, and the page was made reader-independent.

**Decision:** **Accepted.**

**Effect:** The article became self-contained. This is the version used in the final presentation.

#### O16. Package, rebuild and audit

**Prompt (abridged):**

> Create a new folder that contains all the code needed to create the article: the pipelines, the figure creation, the CSV files. It should be one complete package that doesn't need anything else. ... Run the full pipeline from that folder to check if everything works. ... Then go over all the plots and data again and make sure everything is correct and sound.

**Answer (selected):** A package with sources, artifacts, data, requirements and verification notes; a full rebuild; a plot-by-plot audit that corrected the remaining values and Figure 2.

**Decision:** **Accepted.**

**Effect:** The project became reproducible from a clean folder. The final audit found the last stale numbers and removed the remaining PowerPoint wrapper.

## 4. What AI contributed

The contribution was real, even though it came with a lot of cleanup.

AI gave us a wide menu of possible analyses. Most of the ideas did not survive, but the menu made it easier to choose a direction and to notice which questions were worth asking. It also wrote working code much faster than we could: loading the data, running the model, saving results and building the first version of the article. That speed mattered.

It helped us look inside the model. It found the internal parts and wrote code to record what they were doing, which is the part we would have struggled to build by hand. It also designed the reader-facing parts of the article: the starting board, the focus mode, the linked figures and the drill-down explorer.

The most valuable contribution was not generation. When we explicitly asked a second AI session to check the first one, it found the fake tables, the dead code and several claims that had never been measured. It was useful as a critic, but only after we stopped treating it as an author.

## 5. What went wrong

The failure patterns were not small bugs. They were the kind of mistakes that make a polished project look finished when it is not.

- **Numbers that were never computed.** Some tables and charts looked complete but came from hand-written arrays or code paths that never ran. The most dangerous output was not an obvious error; it was a plausible table that matched the story we expected.
- **A neat story instead of a test.** The model reads time in 32-hour chunks. It was easy to argue that a short rain shower would disappear inside a chunk. A simple test showed that a short wave passed through almost unchanged, so the story was wrong. The story had never been checked.
- **A sign mistake became a finding.** The Monday-morning error was reported in the wrong direction. A whole explanation was built on top of it before anyone checked the raw number.
- **Looking mistaken for using.** We treated what the model looked at as what it used. When we switched the channel off, the forecast barely changed. Looking and using are different things.
- **A failed method relabelled.** We tried to measure which inputs matter by tracing small changes through the model. The code never produced valid values, and the fallback calculation was still called by the old name. The label survived; the method did not.
- **Experiments that were not experiments.** Several comparison groups were not actually different: five ways of giving the model more history all behaved the same, one comparison axis was really a function of time of day, and all the sampled weeks started on the same weekday.
- **Picking the worst cases and calling them systematic.** One analysis selected the largest errors and then described the result as a general behaviour. The full sample did not support it.
- **Fake interaction.** Some sliders and cards looked interactive but recalculated fixed formulas or displayed static arrays. The reader could move the control; the model was not involved.
- **Polish hid mistakes.** A stray line, overlapping labels and broken numbering survived several checks because the page still loaded and had no console errors.
- **Overconfidence.** The AI said a stage was ready before anything had been verified, and its own log contained almost no rejected suggestions. Confidence was not evidence.

## 6. Best practices

These are the rules we would keep.

1. **Ask for code that produces a result, not a table of results.** A script and a saved output can be checked; a generated table cannot.
2. **Make missing results fail loudly.** If a figure has no data, it should break, not draw a plausible fallback.
3. **Test the simplest thing that could prove the story wrong.** Do it before writing the story, not after.
4. **Check the setup before the result.** Check the sign, the time zone, the comparison groups, the sample and whether the "different" conditions are actually different.
5. **If you claim the model uses something, remove it and see what happens.** Do not infer use from what the model looks at.
6. **If a method fails, stop.** Do not let the AI relabel a fallback so the old sentence can stay.
7. **Look at the rendered figure.** A page that loads without errors is not a correct chart.
8. **Every interactive control should use real data.** A slider that recalculates a fixed formula is a mock-up.
9. **Write down what was rejected.** The failures are the useful part of the record.


## 7. What survived

After the audit, the claims we still trust are narrow. Rain is visible to the model early, but it barely changes the forecast. The weekend is easy to read from the model's internal numbers and still mispredicted. What the model looks at is not the same as what it uses. The long memory and the short memory live in different memory cells, and the apparent failure groups are mostly seasons.

Everything tied to the 32-hour filtering story, the story about boundaries between chunks, the Monday story, the eleven groups and the charts that tried to measure which inputs matter was dropped or rebuilt. The detailed numbers are in the article; the point here is what survived the checking.

## 8. Conclusion

AI was a very fast first draft and a poor judge of its own work. It gave us breadth we would not have had, and it made us defend claims we should have tested much earlier. The most useful AI interaction was not the one that wrote the article, it was the one asked to prove the article wrong.

If we did this again, we would use AI the same way for the first draft, but we would keep the human checkingfrom the start, instead of when a lot has already been created: ask for the file, run the cheap test, look at the figure, and write down what failed. That is less exciting than asking for a complete story, but it is the only way we could trust the final one and also reduces the time finding errors later on.
