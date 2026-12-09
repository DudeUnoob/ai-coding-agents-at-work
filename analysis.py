# AI Coding Agents at Work
# Stack Overflow Developer Survey 2025 vs 2026
#
# Damodar Kamani, Aaban Ehsan, Aayan Ehsan, Arav Bazar
#
# Run all cells from top to bottom. You need `data/2025/results.csv` and `data/2026/survey_results_public.csv` (download commands are in the README). Every number in our report is saved to `results.json`.


import json
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import cross_val_score, train_test_split

data_folder = "data"  # folder with the two survey files
results = {}


def percent(values):
    # share of True (or 1) values, as a percent with one decimal
    return round(100 * float(np.mean(values)), 1)


def has_option(column, option):
    # multi-select answers look like "A;B;C"; returns True for rows that include `option`
    found = [isinstance(answer, str) and option in answer.split(";") for answer in column]
    return pd.Series(found, index=column.index)


# 1. Load the data


df25 = pd.read_csv(data_folder + "/2025/results.csv", low_memory=False)
df26 = pd.read_csv(data_folder + "/2026/survey_results_public.csv", low_memory=False)
results["raw_rows"] = {"2025": len(df25), "2026": len(df26)}
results["raw_cols"] = {"2025": df25.shape[1], "2026": df26.shape[1]}


# 2. Professional developers only


# The 2026 survey asks this differently, so each year has its own filter
pro25 = df25[df25["MainBranch"] == "I am a developer by profession"].copy()
is_coder = df26["CodeMain"] == "I create code as a primary part of my job"
is_working = df26["Employment"].isin(["Employed", "Independent contractor, freelancer, or self-employed"])
pro26 = df26[is_coder & is_working].copy()
results["pros"] = {"2025": len(pro25), "2026": len(pro26)}

pro25["ai_user"] = pro25["AISelect"].fillna("").str.startswith("Yes")
pro26["ai_user"] = pro26["AISelect"].notna() & (pro26["AISelect"] != "I don’t use AI tools")
answered25 = pro25[pro25["AISelect"].notna()]  # many people stopped before the AI section
answered26 = pro26[pro26["AISelect"].notna()]

results["answered_ai_q"] = {"2025": len(answered25), "2026": len(answered26)}
results["ai_users"] = {"2025": int(pro25["ai_user"].sum()), "2026": int(pro26["ai_user"].sum())}
results["ai_use_pct"] = {"2025": percent(answered25["ai_user"]), "2026": percent(answered26["ai_user"])}
results["daily_pct"] = {"2025": percent(answered25["AISelect"] == "Yes, I use AI tools daily"),
                        "2026": percent(answered26["AIFreq_1"] == "Daily")}

agents25 = pro25[pro25["AIAgents"].notna()]
results["agent_pct"] = {"2025": percent(agents25["AIAgents"].str.startswith("Yes")),
                        "2026": percent(has_option(answered26["AISelect"], "AI agents or automated workflows"))}
results["coding_agent_pct_2026"] = percent(has_option(answered26["AISelect"], "AI coding assistants or coding agents"))
results["heavy_users_2026"] = percent(pro26["AIDaily"].dropna() == "4+ hours/day")

# most used coding agents in 2026
agent_lists = pro26["AICodeAgentHaveWorkedWith"].dropna()
agent_counts = agent_lists.str.split(";").explode().value_counts().head(6)
results["top_agents_2026"] = {name: round(100 * count / len(agent_lists), 1) for name, count in agent_counts.items()}


# 3. Sentiment toward AI


sent25 = pro25["AISent"].dropna()
sent26 = pro26["AISentiment"].dropna()
results["favorable_pct"] = {"2025": percent(sent25.isin(["Favorable", "Very favorable"])),
                            "2026": percent(sent26.isin(["Very favorable", "Somewhat favorable"]))}
results["unfavorable_pct"] = {"2025": percent(sent25.isin(["Unfavorable", "Very unfavorable"])),
                              "2026": percent(sent26.isin(["Somewhat unfavorable", "Very unfavorable"]))}


# 4. AI on complex tasks


# The only AI question worded the same in both years
complex_scale = {
    "Very poor at handling complex tasks": 1,
    "Bad at handling complex tasks": 2,
    "Neither good or bad at handling complex tasks": 3,
    "Good, but not great at handling complex tasks": 4,
    "Very well at handling complex tasks": 5,
}
pro25["complex"] = pro25["AIComplex"].map(complex_scale)
pro26["complex"] = pro26["AIComplex"].map(complex_scale)

results["complex"] = {}
for year, people in [("2025", pro25), ("2026", pro26)]:
    r = people["complex"].dropna()
    results["complex"][year] = {
        "n": int(len(r)),
        "good_pct": percent(r >= 4),
        "very_well_pct": percent(r == 5),
        "bad_pct": percent(r <= 2),
        "dist": {answer: percent(r == num) for answer, num in complex_scale.items()},
    }

r25 = pro25["complex"].dropna()
r26 = pro26["complex"].dropna()
mw = stats.mannwhitneyu(r26, r25, alternative="greater")  # are 2026 ratings higher?
year_table = pd.crosstab([0] * len(r25) + [1] * len(r26), list(r25) + list(r26))
chi2, chi2_p, dof, _ = stats.chi2_contingency(year_table)
results["complex"]["test"] = {"mannwhitney_p": float(mw.pvalue), "chi2": round(float(chi2), 1),
                              "chi2_p": float(chi2_p), "dof": int(dof)}


# 5. Trust in AI output


# 2026 renamed AIAcc to AITrust and changed the answer options
trust_scale_2025 = {"Highly distrust": 1, "Somewhat distrust": 2, "Neither trust nor distrust": 3,
                    "Somewhat trust": 4, "Highly trust": 5}
trust_scale_2026 = {
    "I do not trust it for most work tasks": 1,
    "I trust it for low-risk work tasks only": 2,
    "I trust it when I can easily verify the output": 3,
    "I trust it for many tasks, but not important work decisions": 4,
    "I trust it for many tasks, including important work decisions": 5,
}
pro25["trust"] = pro25["AIAcc"].map(trust_scale_2025)
pro26["trust"] = pro26["AITrust"].map(trust_scale_2026)
t25 = pro25["trust"].dropna()
t26 = pro26["trust"].dropna()

results["trust_dist"] = {"2025": {a: percent(t25 == n) for a, n in trust_scale_2025.items()},
                         "2026": {a: percent(t26 == n) for a, n in trust_scale_2026.items()}}
results["distrust_pct_2025"] = percent(t25 <= 2)
results["verify_first_2026"] = percent(t26 == 3)  # "I trust it when I can easily verify the output"
results["trust_important_2026"] = percent(t26 == 5)


# 6. Debugging and review problems


frust25 = pro25[pro25["AIFrustration"].notna() & pro25["ai_user"]]
frustrations = {
    "almost_right": "AI solutions that are almost right, but not quite",
    "debug_more_time": "Debugging AI-generated code is more time-consuming",
    "less_confident": "I’ve become less confident in my own problem-solving",
    "hard_to_understand": "It’s hard to understand how or why the code works",
}
results["frustration_2025"] = {k: percent(has_option(frust25["AIFrustration"], v)) for k, v in frustrations.items()}
results["frustration_2025"]["n"] = len(frust25)

mist26 = pro26[pro26["Disruption"].notna()]
mistakes = {
    "plausible_wrong": "Plausible but wrong code",
    "hard_to_review": "Hard-to-review generated code",
    "missing_context": "Missing context",
    "hallucinated_pkg": "Hallucinated package/config",
    "security": "Security/privacy issue",
}
results["disruption_2026"] = {k: percent(has_option(mist26["Disruption"], v)) for k, v in mistakes.items()}
results["disruption_2026"]["n"] = len(mist26)


# 7. Productivity benefit (the outcome)


# 1 = reports a benefit, 0 = does not
# 2025 stores this grid with one column per agreement level, each listing statements
levels = {"Strongly disagree": 1, "Somewhat disagree": 2, "Neutral": 3, "Somewhat agree": 4, "Strongly agree": 5}
statement = "AI agents have increased my productivity."
pro25["prod_lvl"] = np.nan
for level, num in levels.items():
    pro25.loc[has_option(pro25["AIAgentImpact" + level], statement), "prod_lvl"] = num
pro25["benefit"] = np.where(pro25["prod_lvl"].notna(), pro25["prod_lvl"] >= 4, np.nan)

# 2026 dropped that statement, so we use "how useful is AI for implementation"
useful_scale = {"More impractical than useful, not useful": 1, "No strong opinion": 2, "Useful": 3, "Very useful": 4}
pro26["prod_lvl"] = pro26["AIImpact_2"].map(useful_scale)
pro26["benefit"] = np.where(pro26["prod_lvl"].notna(), pro26["prod_lvl"] >= 3, np.nan)

results["benefit_pct"] = {"2025": percent(pro25["benefit"].dropna()), "2026": percent(pro26["benefit"].dropna())}
results["benefit_n"] = {"2025": int(pro25["benefit"].notna().sum()), "2026": int(pro26["benefit"].notna().sum())}

# 2026: usefulness + satisfaction for all seven tasks (columns _1 to _7)
tasks = ["Design", "Implementation", "Review", "Debugging/refactoring", "Documentation",
         "Architecture exploration", "Communication"]
sat_scale = {"Greatly decreased": -2, "Somewhat decreased": -1, "No change": 0,
             "Somewhat improved": 1, "Greatly improved": 2}
results["task_useful_2026"] = {}
results["task_satisfaction_2026"] = {}
for i, task in enumerate(tasks, start=1):
    useful = pro26["AIImpact_" + str(i)].map(useful_scale).dropna()
    sat = pro26["AISat_" + str(i)].map(sat_scale).dropna()
    results["task_useful_2026"][task] = percent(useful >= 3)
    results["task_satisfaction_2026"][task] = {"improved": percent(sat > 0), "decreased": percent(sat < 0)}

# 2025: how many agree with each agent-impact statement
statements = [
    "AI agents have increased my productivity.",
    "AI agents have reduced the time spent on specific development tasks.",
    "AI agents have helped me automate repetitive tasks.",
    "AI agents have accelerated my learning about new technologies or codebases.",
    "AI agents have helped me solve complex problems more effectively.",
    "AI agents have improved the quality of my code.",
    "AI agents have improved collaboration within my team.",
]
results["agent_impact_2025"] = {}
for s in statements:
    picked = {level: has_option(pro25["AIAgentImpact" + level], s) for level in levels}
    agreed = picked["Somewhat agree"] | picked["Strongly agree"]
    rated = agreed | picked["Neutral"] | picked["Somewhat disagree"] | picked["Strongly disagree"]
    results["agent_impact_2025"][s.replace("AI agents have ", "").rstrip(".")] = percent(agreed[rated])


# 8. Trust vs benefit


results["trust_vs_benefit"] = {}
for year, people, scale in [("2025", pro25, trust_scale_2025), ("2026", pro26, trust_scale_2026)]:
    g = people[people["trust"].notna() & people["benefit"].notna()]
    table = pd.crosstab(g["trust"], g["benefit"])
    chi2, p, dof, _ = stats.chi2_contingency(table)
    total = table.values.sum()
    cramers_v = np.sqrt(chi2 / (total * (min(table.shape) - 1)))  # 0.1 small, 0.3 moderate
    rho, rho_p = stats.spearmanr(g["trust"], g["prod_lvl"])

    benefit_by_trust, n_by_trust = {}, {}
    for answer, num in scale.items():
        level = g[g["trust"] == num]
        if len(level) > 0:
            benefit_by_trust[answer] = percent(level["benefit"])
            n_by_trust[answer] = int(len(level))

    results["trust_vs_benefit"][year] = {
        "n": int(total), "chi2": round(chi2, 1), "p": float(p), "dof": int(dof),
        "cramers_v": round(float(cramers_v), 3), "spearman_rho": round(float(rho), 3),
        "spearman_p": float(rho_p), "benefit_by_trust": benefit_by_trust, "n_by_trust": n_by_trust,
    }


# 9. Experience and company size


def experience_group(years):
    if pd.isna(years):
        return np.nan
    if years <= 2:
        return "0-2 yrs"
    if years <= 5:
        return "3-5 yrs"
    if years <= 10:
        return "6-10 yrs"
    if years <= 20:
        return "11-20 yrs"
    return "21+ yrs"


exp_groups = ["0-2 yrs", "3-5 yrs", "6-10 yrs", "11-20 yrs", "21+ yrs"]
org_scale = {
    "Just me - I am a freelancer, sole proprietor, etc.": 0, "Less than 20 employees": 1,
    "20 to 99 employees": 2, "100 to 499 employees": 3, "500 to 999 employees": 4,
    "1,000 to 4,999 employees": 5, "5,000 to 9,999 employees": 6, "10,000 or more employees": 7,
}
org_names = ["Solo", "<20", "20-99", "100-499", "500-999", "1k-5k", "5k-10k", "10k+"]

results["cleaning"] = {}
for year, people in [("2025", pro25), ("2026", pro26)]:
    years = pd.to_numeric(people["WorkExp"], errors="coerce")
    results["cleaning"]["workexp_gt50_" + year] = int((years > 50).sum())
    people["workexp"] = years.where(years <= 50)  # over 50 years is not believable, treat as missing
    people["exp_bin"] = people["workexp"].apply(experience_group)
    people["org"] = people["OrgSize"].map(org_scale)  # "I don't know" becomes missing

# AIToolCount has values up to 10^15, so we leave it out of the analysis
tools_all = pd.to_numeric(df26["AIToolCount"], errors="coerce")
results["cleaning"]["aitoolcount_max_2026"] = float(tools_all.max())
results["cleaning"]["aitoolcount_gt50_2026"] = int((tools_all > 50).sum())
results["cleaning"]["aitoolcount_median_2026"] = float(pd.to_numeric(pro26["AIToolCount"], errors="coerce").median())

results["by_experience"] = {}
results["by_org"] = {}
for year, people in [("2025", pro25), ("2026", pro26)]:
    results["by_experience"][year] = {}
    for name in exp_groups:
        g = people[people["exp_bin"] == name]
        results["by_experience"][year][name] = {
            "benefit": percent(g["benefit"].dropna()), "trust_high": percent(g["trust"].dropna() >= 4),
            "complex_good": percent(g["complex"].dropna() >= 4), "n_benefit": int(g["benefit"].notna().sum()),
        }
    results["by_org"][year] = {}
    for num, name in enumerate(org_names):
        g = people[people["org"] == num]
        results["by_org"][year][name] = {
            "benefit": percent(g["benefit"].dropna()), "trust_high": percent(g["trust"].dropna() >= 4),
            "n_benefit": int(g["benefit"].notna().sum()),
        }

    for col, where in [("workexp", "by_experience"), ("org", "by_org")]:
        g = people[people[col].notna() & people["benefit"].notna()]
        rho, p = stats.spearmanr(g[col], g["prod_lvl"])
        results[where][year]["_spearman"] = {"rho": round(float(rho), 3), "p": float(p), "n": len(g)}


# 10. Logistic regression


pro25["daily"] = (pro25["AISelect"] == "Yes, I use AI tools daily").astype(float)
pro26["daily"] = (pro26["AIFreq_1"] == "Daily").astype(float)
pro25["debug_burden"] = has_option(pro25["AIFrustration"], "Debugging AI-generated code is more time-consuming").astype(float)
pro26["debug_burden"] = has_option(pro26["Disruption"], "Hard-to-review generated code").astype(float)

features = ["trust", "complex", "workexp", "org", "daily", "debug_burden"]
nice_names = {"trust": "Trust in AI output", "complex": "AI handles complex tasks", "workexp": "Years of experience",
              "org": "Organization size", "daily": "Daily AI use", "debug_burden": "Debug/review burden"}


def fit_logistic_regression(people):
    g = people[features + ["benefit"]].dropna()  # only people who answered everything
    X = g[features].astype(float)
    X = (X - X.mean()) / X.std()  # standardize, so odds ratios are "per 1 standard deviation"
    y = g["benefit"].values

    model = LogisticRegression(penalty=None, max_iter=2000).fit(X, y)

    # sklearn doesn't give confidence intervals, so we compute them:
    # standard errors = sqrt of the diagonal of the inverse information matrix
    X1 = np.c_[np.ones(len(X)), X.values]
    p = model.predict_proba(X)[:, 1]
    cov = np.linalg.inv(X1.T @ (X1 * (p * (1 - p))[:, None]))
    se = np.sqrt(np.diag(cov))[1:]

    auc = cross_val_score(LogisticRegression(penalty=None, max_iter=2000), X, y, cv=5, scoring="roc_auc")
    out = {"n": int(len(g)), "base_rate": percent(y), "cv_auc": round(float(auc.mean()), 3), "coef": {}}
    for i, f in enumerate(features):
        b = model.coef_[0][i]
        out["coef"][nice_names[f]] = {
            "odds_ratio": round(float(np.exp(b)), 2),
            "ci_low": round(float(np.exp(b - 1.96 * se[i])), 2),
            "ci_high": round(float(np.exp(b + 1.96 * se[i])), 2),
            "p": float(2 * stats.norm.sf(abs(b / se[i]))),
        }
    return out


results["logit"] = {"2025": fit_logistic_regression(pro25), "2026": fit_logistic_regression(pro26)}


# 11. Model evaluation


# Compare against a baseline that always guesses "yes"
def evaluate_model(people):
    g = people[features + ["benefit"]].dropna()
    X = g[features].astype(float)
    y = g["benefit"].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    mean, std = X_train.mean(), X_train.std()  # standardize using the training set only
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    guesses = {
        "baseline": np.full(len(y_test), 1.0 if y_train.mean() >= 0.5 else 0.0),
        "logistic": LogisticRegression(max_iter=2000).fit(X_train, y_train).predict(X_test),
        "balanced_logistic": LogisticRegression(max_iter=2000, class_weight="balanced")
                             .fit(X_train, y_train).predict(X_test),
    }
    out = {"n_train": int(len(y_train)), "n_test": int(len(y_test))}
    for name, guess in guesses.items():
        out[name] = {
            "accuracy": round(float(accuracy_score(y_test, guess)), 3),
            "balanced_accuracy": round(float(balanced_accuracy_score(y_test, guess)), 3),
            "macro_f1": round(float(f1_score(y_test, guess, average="macro")), 3),
            "no_benefit_recall": round(float(np.mean(guess[y_test == 0] == 0)), 3),
        }
    return out


results["model_eval"] = {"2025": evaluate_model(pro25), "2026": evaluate_model(pro26)}


# 12. Robustness check (2025 agent users)


agent_users = pro25[pro25["AIAgents"].fillna("").str.startswith("Yes") & pro25["benefit"].notna()]
freq_answers = ["Yes, I use AI agents at work daily", "Yes, I use AI agents at work weekly",
                "Yes, I use AI agents at work monthly or infrequently"]
chi2, p, _, _ = stats.chi2_contingency(pd.crosstab(agent_users["trust"], agent_users["benefit"]))
autocomplete_only = pro25["AIAgents"] == "No, I use AI exclusively in copilot/autocomplete mode"

results["agent_users_2025"] = {
    "n": int(len(agent_users)),
    "benefit_pct": percent(agent_users["benefit"]),
    "autocomplete_only_rated": int((pro25["benefit"].notna() & autocomplete_only).sum()),
    "benefit_by_trust": {a: percent(agent_users[agent_users["trust"] == n]["benefit"])
                         for a, n in trust_scale_2025.items()},
    "benefit_by_frequency": {a: {"benefit": percent(agent_users[agent_users["AIAgents"] == a]["benefit"]),
                                 "n": int((agent_users["AIAgents"] == a).sum())} for a in freq_answers},
    "trust_chi2": round(float(chi2), 1),
    "trust_p": float(p),
}


# 13. Company policy, skills and job satisfaction


both = pro26[pro26["AIUse"].notna() & pro26["AISentiment"].notna()]
favorable = both["AISentiment"].isin(["Very favorable", "Somewhat favorable"])
results["org_policy_2026"] = {}
for policy in both["AIUse"].value_counts().index:
    if policy != "Not sure":
        here = both["AIUse"] == policy
        results["org_policy_2026"][policy] = {"favorable": percent(favorable[here]), "n": int(here.sum())}

avoid = pro26["AIAvoid"].dropna()
results["avoid_2026"] = {reason: percent(avoid == reason) for reason in avoid.value_counts().index}
results["deskilling"] = {
    "2025_less_confident": results["frustration_2025"]["less_confident"],
    "2026_avoid_skill_loss": percent(avoid == "Concern over losing job skills or training an AI to replace you"),
}

delegate = pro26["KnowAgentDelegate"].dropna()
top_delegate = delegate.str.split(";").explode().value_counts().head(6)
results["delegated_2026"] = {task: round(100 * c / len(delegate), 1) for task, c in top_delegate.items()}

hours = ["<1 hour and not every day", "<1 hour every day", "1-2 hours/day", "2-4 hours/day", "4+ hours/day"]
results["hours_vs_benefit_2026"] = {h: percent(pro26[pro26["AIDaily"] == h]["benefit"].dropna()) for h in hours}

# job satisfaction for people who benefit vs those who don't
results["jobsat_by_benefit"] = {}
for year, people in [("2025", pro25), ("2026", pro26)]:
    yes = people[people["benefit"] == 1]["JobSat"]
    no = people[people["benefit"] == 0]["JobSat"]
    results["jobsat_by_benefit"][year] = {"benefit": round(float(yes.mean()), 2),
                                          "no_benefit": round(float(no.mean()), 2),
                                          "mw_p": float(stats.mannwhitneyu(yes.dropna(), no.dropna()).pvalue)}


# Save results


with open("results.json", "w") as file:
    json.dump(results, file, indent=2, ensure_ascii=False)
print(json.dumps(results, indent=2, ensure_ascii=False))
print("\nSaved results.json")
