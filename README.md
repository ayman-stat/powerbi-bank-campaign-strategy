# Bank Campaign Optimization

**Response propensity and contact policy** · Banking / Marketing

[![ci](https://github.com/ayman-stat/powerbi-bank-campaign-strategy/actions/workflows/ci.yml/badge.svg)](https://github.com/ayman-stat/powerbi-bank-campaign-strategy/actions/workflows/ci.yml) · [Research notebooks](ds/README.md) · [Model card](ds/model_card.md) · [Architecture](docs/architecture.md) · [Case study](https://mohamedaymanstat.vercel.app/case-studies/retail-bank-campaign-strategy) · [Portfolio](https://mohamedaymanstat.vercel.app) · [CV](https://mohamedaymanstat.vercel.app/resume.pdf)

**Business question:** Which clients should a bank call in a term-deposit campaign, and when should it stop calling?

| Dataset / evidence | Scale or validation | Headline result |
| :--- | :--- | :--- |
| 41K historical contacts | 0.751 logistic holdout AUC | LightGBM AUC 0.80 on a random split vs 0.72 on a temporal split |

**Recommendation:** The simpler logistic model with macro inputs is competitive with LightGBM. Use propensity for ordering contacts and test eligibility changes prospectively.

> **Evidence type: public data.** UCI Bank Marketing (41,188 phone contacts, May 2008 - Nov 2010). Propensity is not a treatment effect, and the contact-cap result is retrospective. Results are historical analyses or offline simulations unless explicitly identified as randomized experimental estimates. No client or employer data is used, and no deployment is claimed.

[![Campaign overview — report preview](docs/img/01-campaign-overview.png)](docs/img/01-campaign-overview.png)

**Explore:** [Key findings](#key-findings) · [Research workflow](#research-workflow) · [Research evidence](#research-evidence) · [Dashboard gallery](#dashboard-gallery) · [Reproduce the report](#reproduce-the-report) · [Engineering checks](#engineering-checks)

## Decision context

Prioritise outbound contacts while controlling contact costs and respecting customer preferences.

**Evidence boundary:** Response propensity is not incremental treatment effect. The date reconstruction and observed historical call-cap simulation cannot establish causal impact of a new contact policy.

**Release gate:** Validate on a future campaign, enforce opt-outs and contact limits, and use a randomized policy test before changing customer eligibility.

This is an independent public-data case study, not a deployed client system. See the [architecture and reproducibility guide](docs/architecture.md) and the [model card](ds/model_card.md).

## Key findings

- Conversion rose from 5% to 52% as the 3-month Euribor fell from 4.6% to 0.8%: the macro backdrop dominated the campaign.
- Students and retirees convert at 2-3x the campaign average; blue-collar clients at 0.6x. Much of that gap is timing: within a single period the lift shrinks, because those groups were called more in the high-conversion months ([notebook 01](ds/notebooks/01_eda.ipynb)).
- A retrospective five-call cap would exclude 15% of observed calls while retaining 96% of observed subscriptions; a prospective test is needed.
- Clients who said yes to a previous campaign convert at 65%.

## Semantic model and business intelligence

- Field parameter `Segment by` (8 dimensions) driving a lift chart and scorecard.
- What-if table `Attempt Cap` with an exact simulation of calls saved and subscriptions lost, plus a trade-off curve that ignores the slicer (visual interactions).
- DAX user-defined function `Lift`; measures documented in display folders.

## Research workflow

Three notebooks add what the report does not have: a propensity model validated out of time, and a contact policy priced in money. Full results, figures and the model card: [ds/README.md](ds/README.md).

- [01 · EDA](ds/notebooks/01_eda.ipynb): the rise in conversion came with a 20-fold smaller, warmer call list; segment lifts shrink within a period; call duration is excluded because it is known only after the call.
- [02 · Propensity model](ds/notebooks/02_propensity_model.ipynb): random cross-validation reports AUC 0.80 where the real future gives 0.72; the champion (logistic regression with macro inputs) scores 0.751 out of time, tied with LightGBM.
- [03 · Contact policy](ds/notebooks/03_contact_policy.ipynb): the cap at five calls is reproduced (15% fewer calls, 96% of subscriptions) and is the policy that holds up across cost assumptions; a randomised holdout design to prove it.

## Research evidence

| Validation comparison | Contact policy scenarios |
| :---: | :---: |
| [![Validation comparison](ds/figures/02-cv-vs-oot.png)](ds/figures/02-cv-vs-oot.png) | [![Contact policy scenarios](ds/figures/03-policy-value.png)](ds/figures/03-policy-value.png) |

## Dashboard gallery

| Page | Preview |
|---|---|
| 1. Campaign overview | <img src="docs/img/01-campaign-overview.png" width="420"> |
| 2. Segment lift | <img src="docs/img/02-segment-lift.png" width="420"> |
| 3. Contact strategy simulator | <img src="docs/img/03-contact-strategy-simulator.png" width="420"> |
| 4. Timing & macro | <img src="docs/img/04-timing-macro.png" width="420"> |
| 5. About & method | <img src="docs/img/05-about-method.png" width="420"> |

## Design

- Identity: **Private bank**: ivory paper, deep green and brass, Georgia action titles, dark left navigation rail, KPI tiles.
- Every page states its finding as the title, names its source in the footer and uses readable field names.
- Value-driven colour (gradients) on bars, conditional formatting in tables, numbers right-aligned under right-aligned headers.
- Each report in this portfolio has its own visual identity; see the other repos linked below.

## Data

- [UCI Bank Marketing (bank-additional-full)](https://archive.ics.uci.edu/dataset/222/bank+marketing): 41,188 contacts, May 2008 - Nov 2010 (Moro, Rita & Cortez, 2014). Licence: CC BY 4.0.

The derived CSVs in `data/` are built by `etl/build_data.py` and keep the source licence above.

## Reproduce the report

1. Open `BankCampaignStrategy.pbip` in Power BI Desktop (October 2026 or later; PBIR and DAX user-defined functions).
2. Refresh. The model reads `data/*.csv` straight from this GitHub repo (parameter `DataSource` = GitHub), so no setup or gateway is needed.
3. To rebuild everything from source:

```bash
pip install pandas numpy scikit-learn scipy openpyxl xlrd pyarrow
python etl/build_data.py      # source data -> data/*.csv (and models, where relevant)
python build/model.py         # writes the TMDL semantic model
python build/report.py        # writes the PBIR report
```

The report and model are generated from code (`build/`, using a shared design toolkit), so every visual, measure and page is reviewable in a diff.

## Engineering checks

```bash
python -m pip install -r requirements-ci.txt
ruff check ds tests
pytest -q
```

These synthetic-data checks do not regenerate the datasets, execute all research notebooks, or validate the Power BI report in Desktop. For the full data-science workflow, follow [ds/README.md](ds/README.md).

## Limitations

- The file has no year column: the ETL rebuilds it from the date-ordered rows and asserts the documented range.
- Call duration is known only after a call ends, so it is reported as an outcome and never used for targeting.

## Related case studies

- [Olist Marketplace Performance](https://github.com/ayman-stat/powerbi-olist-marketplace): E-commerce / marketplace
- [CVM Command Centre: retention, churn and offer experiments](https://github.com/ayman-stat/powerbi-cvm-experiments): CVM / retention / experimentation
- [Retail Network Performance](https://github.com/ayman-stat/powerbi-retail-network): Retail / store operations
- [Card Portfolio & Risk](https://github.com/ayman-stat/powerbi-card-portfolio-risk): Payments / cards / credit risk
- [Telecom Churn & Subscriber Value](https://github.com/ayman-stat/powerbi-telecom-churn-value): Telecom / CVM

---
## Work with me

Mohamed Ayman, Senior Data Scientist: customer analytics, experimentation and applied statistics. Open to senior roles (remote, or relocating to KSA, UAE or Qatar), part-time contracts and scoped projects.

[Hire me](https://mohamedaymanstat.vercel.app/hire) · [Consulting services](https://mohamedaymanstat.vercel.app/services) · [Case study](https://mohamedaymanstat.vercel.app/case-studies/retail-bank-campaign-strategy) · [Portfolio](https://mohamedaymanstat.vercel.app) · [CV (PDF)](https://mohamedaymanstat.vercel.app/resume.pdf) · [LinkedIn](https://www.linkedin.com/in/mohamed-ghareb/) · [GitHub](https://github.com/ayman-stat)
