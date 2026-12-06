# AI4VIS — Phase I Midpoint Reflection

**Project:** Jurassic Bikes — TiRex-2 and Washington, DC Capital Bikeshare  
**AI-aided pair (Phase I):** İlknur Ulaş (k12515085) and David Kopper (k11942043)   
**Phase I question:** How does the model behave?  
**Interaction record:** [`ai-interactions/Jurassic_Bikes_Phase_I_AI_interaction.md`](ai-interactions/Jurassic_Bikes_Phase_I_AI_interaction.md)

## How AI assistance influenced our analysis

We used ChatGPT as a collaborator in designing visualizations for the **external input–output behavior** of a pretrained TiRex-2 forecasting model. Our central comparison was between **calendar-only** forecasts and forecasts that also received **historical weather** covariates. AI assistance helped us turn an initial actual-versus-predicted line plot into a broader diagnostic workflow: rolling-origin forecasts, daily MAE comparisons, a signed-error Date × Hour heatmap, and weather- and demand-conditioned error analysis.

The most useful AI contribution was not any individual plot. It was the ability to propose complementary views and explain what each could reveal. For instance, a 24-hour forecast illustrates the task, daily MAE shows variability between dates, and a signed-error heatmap reveals systematic overprediction and underprediction. We kept these questions separate rather than treating one aggregate accuracy score as a complete description of the model.

## Decisions we accepted, challenged, or refined

We accepted the suggestion to compare the two model configurations over identical forecast windows using **336 hours of context and a 24-hour prediction horizon**. We also retained signed forecast errors and p10–p90 interval coverage so that we could examine bias and uncertainty, not just average error.

The most important **correction** concerned the evaluation period. AI initially proposed **May–June 2024** as a manageable pilot. After examining the daily-error visualizations, we recognized that these months offered limited cold-weather coverage. We extended the data to **December 2023–June 2024**, retaining the experimental design but checking timestamp alignment and the daylight-saving transition. Later, we replaced a 64-day evaluation sample with **all 198 eligible days**, requiring the plots and reported metrics to be updated.

We also refined the visualization question. Although an absolute-error heatmap could show where errors are largest, we ultimately **accepted the signed-error heatmap** of the weather-conditioned forecast, using a diverging red–blue scale to distinguish overprediction from underprediction. For adverse-weather comparisons, we rejected the assumption that supplying historical weather must improve predictions. Instead, we compared both configurations within observed precipitation categories and allowed for positive, negative, or negligible effects.

## Failure patterns and limitations of AI assistance

- **Convenient defaults may narrow the research question.** The initial May–June sample was computationally manageable but did not provide the seasonal coverage we wanted.
- **Generated implementation can diverge from the prompt.** The original request included explicit month, holiday, and cloud-cover covariates and RMSE reporting; these were not all present in the final notebook. Checking actual model inputs and outputs was essential.
- **A plausible visualization can still be misleading.** A single forecast cannot represent the full evaluation period, and a dense daily heatmap can be difficult to read. Plot type, color encoding, and sample size must fit the question.


## What the completed evaluation taught us

On **198 evaluated days (4,752 hourly forecasts)**, calendar-only MAE was approximately **116.63 rentals/hour**, compared with **116.49 rentals/hour** with historical weather: a negligible difference. Historical weather lowered daily MAE on **109 of 198 days**. Meanwhile, forecast errors were substantially higher in observed rainy hours, and the analysis revealed difficulties around abrupt changes in demand. The weather-conditioned p10–p90 interval covered approximately **78.6%** of observed hourly counts.

These results illustrate why our visualizations needed to go beyond a headline MAE comparison. The most informative finding was not that historical weather improved the overall forecast—it barely did—but that **model errors varied across conditions and demand regimes**.

## Comparison of the AI-aided and human-only pairs

Both pairs investigated the **external input–output behavior of pretrained TiRex-2** on hourly Washington, DC Capital Bikeshare demand, but each group selected different experimental questions and evaluation protocols. Therefore, we compare **analytical approaches and findings**, not only raw accuracy scores.

The **human-only pair (Deniz and Hassan)** focused on **calendar-related bias and rainfall sensitivity**. They evaluated one-week forecasting windows over a broader 2020–2026 period, compared context lengths of 14, 90, 180, and 365 days, and shifted the prediction start by one day to examine possible starting-day effects. They also compared prediction bias and MAE across rainfall intensities and day types, and explored a rainfall counterfactual by setting precipitation to zero.

The **AI-aided pair (İlknur and David)** focused on **conditional forecast accuracy and failure patterns**. Using a fixed 14-day context and a 24-hour forecast horizon, we compared calendar-only inputs against calendar plus *historical* weather. We evaluated all 198 eligible days from December 2023 through June 2024 and used daily MAE curves, weather-improvement plots, a signed date × hour bias heatmap, and error comparisons by precipitation, temperature, demand level, and abrupt demand changes. Our results showed negligible overall improvement from historical weather (MAE 116.63 versus 116.49 rentals/hour), but higher errors in rainy conditions and during abrupt demand changes.

**What the comparison reveals:** The human-only investigation explored **how the choice of context length, forecast starting day, and rainfall counterfactuals changes model behavior**. Our AI-aided investigation explored **where and under which observed conditions errors concentrate**, and whether adding past weather helps. These analyses are complementary, but they are **not a controlled AI-versus-human performance experiment**: the pairs used different date ranges, forecast horizons, and research questions. We therefore cannot attribute differences in numerical performance, analysis quality, or time spent solely to Generative AI.

From the AI-aided workflow, we can identify concrete benefits—rapidly proposing complementary visualizations and expanding the analysis from a single forecast to conditional error studies—but also limitations. We needed to challenge the initially narrow May–June sample, verify generated inputs and metrics, and reject an unsupported assumption that historical weather must reduce errors. The human-only results offer an additional perspective through context-length comparisons and rainfall counterfactuals, which our own analysis did not reproduce. **The key lesson is that AI can broaden analytical exploration, while human judgment remains necessary to choose meaningful experiments, verify implementation, and interpret the results.**


Our main lesson is to treat AI recommendations as **proposals to verify**, not as verified findings. 
