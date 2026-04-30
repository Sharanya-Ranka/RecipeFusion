import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import linregress
from sklearn.metrics import cohen_kappa_score


class RecipeEvaluationAnalyzer:
    def __init__(self, df: pd.DataFrame):
        """
        Initialize the analyzer with the evaluations dataframe.
        """
        self.df = df.copy()

        # Set common styling for all plots
        sns.set_theme(style="whitegrid", palette="muted")
        plt.rcParams.update({"figure.dpi": 300, "savefig.bbox": "tight"})

    def task1_basic_display(self):
        """
        Task 1: Clustered bar plots for Qwen4b/Llama8b (Base & FT).
        Two separate plots for ChatGPT and Gemini showing average scores per dimension.
        """
        print("Running Task 1: Basic Display (Clustered Bar Plots)...")
        evaluators = ["gpt5mini", "gemini25flash"]

        fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
        fig.suptitle("Model Performance by Dimension", fontsize=16)

        for i, evaluator in enumerate(evaluators):
            # Filter data for specific evaluator
            subset = self.df[self.df["evaluator"] == evaluator]

            # breakpoint()

            # Group and calculate mean
            mean_scores = (
                subset.groupby(["model", "dimension"])["score"].mean().reset_index()
            )

            # Create clustered bar plot
            sns.barplot(
                data=mean_scores, x="model", y="score", hue="dimension", ax=axes[i]
            )
            axes[i].set_title(f"Evaluator: {evaluator}")
            axes[i].set_ylim(0, 5)
            axes[i].set_xlabel("Model")
            axes[i].set_ylabel("Average Score")
            axes[i].tick_params(axis="x", rotation=45)
            axes[i].legend(
                title="Dimension", bbox_to_anchor=(1.05, 1), loc="upper left"
            )

        plt.tight_layout()
        plt.savefig("task1_basic_display.png")
        plt.close()

    def task2_finetuned_vs_base(self):
        """
        Task 2: Finetuned vs Base scores (Llama8b vs Qwen4b).
        Clustered bar plots averaging over dimensions, cuisine pairs, and evaluators.
        """
        print("Running Task 2: Finetuned vs Base Comparison...")

        # Extract family and version from the model name
        df_copy = self.df.copy()
        df_copy["family"] = df_copy["model"].apply(
            lambda x: (
                "Llama-8b"
                if "llama" in x
                else "Qwen-4b" if "qwen" in x else "ChatGPT5Mini"
            )
        )
        df_copy["version"] = df_copy["model"].apply(
            lambda x: "Fine-tuned" if "ft" in x else "Base"
        )

        # Average over all other attributes
        mean_scores = (
            df_copy.groupby(["family", "version"])["score"].mean().reset_index()
        )

        plt.figure(figsize=(8, 6))
        sns.barplot(data=mean_scores, x="family", y="score", hue="version")
        plt.title(
            "Overall Impact of Finetuning by Model Family\n(Averaged across dimensions & cuisines)"
        )
        plt.ylim(0, 5)
        plt.xlabel("Model Family")
        plt.ylabel("Average Score")
        plt.legend(title="Version")

        plt.tight_layout()
        plt.savefig("task2_finetuned_vs_base.png")
        plt.close()

    def task3_scores_correlation(self):
        """
        Task 3: Scores correlation - ChatGPT(x) vs Gemini(y) for the exact same datapoints.
        Scatterplot with jitter, regression line, slope, and R^2.
        """
        print("Running Task 3: Evaluator Correlation Scatterplot...")

        # Pivot table so ChatGPT and Gemini are columns side-by-side for the same datapoint
        df = self.df[self.df["dimension"] == "culinary_creativity"]
        pivot_df = df.pivot_table(
            index=["model", "cuisinea", "cuisineb", "dimension"],
            columns="evaluator",
            values="score",
        ).dropna()

        chatgpt_scores = pivot_df["gpt5mini"]
        gemini_scores = pivot_df["gemini25flash"]

        breakpoint()

        kappa = cohen_kappa_score(chatgpt_scores, gemini_scores, weights="linear")
        print(f"Weighted Kappa: {kappa}")
        from sklearn.metrics import confusion_matrix

        # Generate confusion matrix
        cm = confusion_matrix(chatgpt_scores, gemini_scores, labels=[1, 2, 3, 4, 5])

        # Plotting
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=[1, 2, 3, 4, 5],
            yticklabels=[1, 2, 3, 4, 5],
        )
        plt.xlabel("Gemini 2.5 Flash")
        plt.ylabel("ChatGPT 5 mini")
        plt.title("Agreement Heatmap (Raw Counts)")
        # plt.show()

        plt.tight_layout()
        plt.savefig("task3_correlation.png")
        plt.close()

        # # Calculate regression stats
        # slope, intercept, r_value, p_value, std_err = linregress(x, y)
        # r_squared = r_value**2

        # plt.figure(figsize=(8, 8))

        # # Use sns.regplot with jitter because raw scores (0-5) will overlap heavily
        # sns.regplot(
        #     x=x,
        #     y=y,
        #     x_jitter=0.15,
        #     y_jitter=0.15,
        #     scatter_kws={"alpha": 0.15, "color": "blue"},
        #     line_kws={
        #         "color": "red",
        #         "label": f"Fit: y={slope:.2f}x+{intercept:.2f}\n$R^2$={r_squared:.3f}",
        #     },
        # )

        # plt.title(f"Evaluator Agreement: ChatGPT vs Gemini")
        # plt.xlabel("ChatGPT 5 Mini Score")
        # plt.ylabel("Gemini 2.5 Flash Score")
        # plt.xlim(-0.5, 5.5)
        # plt.ylim(-0.5, 5.5)
        # plt.legend()

        # plt.tight_layout()
        # plt.savefig("task3_correlation.png")
        # plt.close()

    def task4_cuisine_finetuning_impact(self):
        """
        Task 4: Zero-Shot representation check (French vs others).
        Compare average score for each cuisine before & after finetuning, evaluated by ChatGPT.
        """
        print("Running Task 4: Cuisine Improvements (French zero-shot focus)...")

        # Filter strictly for ChatGPT evaluations
        df_gpt = self.df[self.df["evaluator"] == "gpt5mini"].copy()
        df_gpt["version"] = df_gpt["model"].apply(
            lambda x: "Fine-tuned" if "ft" in x else "Base"
        )

        # Since a recipe uses two cuisines (cuisinea, cuisineb), we melt them into one
        # column to get the average score representing that specific cuisine.
        melted = pd.melt(
            df_gpt,
            id_vars=["version", "score"],
            value_vars=["cuisinea", "cuisineb"],
            value_name="cuisine",
        )

        # Calculate means
        cuisine_scores = (
            melted.groupby(["cuisine", "version"])["score"].mean().reset_index()
        )

        # Sort values logically (so French stands out, or just alphabetically)
        cuisine_scores = cuisine_scores.sort_values(by="cuisine")

        plt.figure(figsize=(16, 6))
        ax = sns.barplot(data=cuisine_scores, x="cuisine", y="score", hue="version")

        plt.title(
            'Average Representation Score per Cuisine (ChatGPT evaluations)\nBase vs Fine-tuned (Note unseen "French" test data)',
            fontsize=14,
        )
        plt.xlabel("Cuisine")
        plt.ylabel("Average Score")
        plt.ylim(0, 5)
        plt.xticks(rotation=45, ha="right")

        # Highlight 'French' label in red on the x-axis to draw attention
        for tick_label in ax.get_xticklabels():
            if tick_label.get_text() == "French":
                tick_label.set_color("red")
                tick_label.set_fontweight("bold")

        plt.legend(title="Model Version")
        plt.tight_layout()
        plt.savefig("task4_cuisine_impact.png")
        plt.close()

    def task5_distribution_differences(self):
        """
        Task 5 (Modified again): Evaluator distribution differences using
        overlapping, transparent histograms with KDE plots.
        Focuses on raw score frequencies, disregarding other features.
        """
        print("Running Task 5: Evaluator Score Distributions (Overlapping + KDE)...")

        plt.figure(figsize=(10, 6))

        # Plot overlapping histograms with KDE for the raw scores
        sns.histplot(
            data=self.df,
            x="score",
            hue="evaluator",
            discrete=True,  # Perfectly centers bins on integers 0-5
            multiple="layer",  # Overlaps the histograms
            alpha=0.4,  # Makes the layers transparent
            kde=True,  # Adds the smooth density curves
            kde_kws={"bw_adjust": 2.0},
            shrink=0.8,  # Leaves a slight gap between bars for readability
            palette="muted",
        )

        plt.title(
            "Score Distribution Comparison by Evaluator\n(Aggregated across all models, dimensions, and cuisines)"
        )
        plt.xlabel("Score (0-5)")
        plt.ylabel("Frequency (Count)")

        # Lock x-ticks to the exact score values
        plt.xticks(range(6))

        plt.tight_layout()
        plt.savefig("task5_distribution_diff.png")
        plt.close()

    def task6_custom(self):
        """
        Task 3: Scores correlation - ChatGPT(x) vs Gemini(y) for the exact same datapoints.
        Scatterplot with jitter, regression line, slope, and R^2.
        """
        print("Running Task 6:")

        # Pivot table so ChatGPT and Gemini are columns side-by-side for the same datapoint
        pivot_df = df.pivot_table(
            index=["model", "cuisinea", "cuisineb", "dimension"],
            columns="evaluator",
            values="score",
        ).dropna()

        breakpoint()

    def run_all(self):
        """Helper to run all tasks sequentially."""
        # self.task1_basic_display()
        # self.task2_finetuned_vs_base()
        # self.task3_scores_correlation()
        # self.task4_cuisine_finetuning_impact()
        # self.task5_distribution_differences()
        self.task6_custom()
        print(
            "All analyses completed successfully! Plots have been saved to your directory."
        )


# ==========================================
# HOW TO USE THIS SCRIPT WITH YOUR DATAFRAME
# ==========================================
if __name__ == "__main__":
    # 1. Assuming you already have your dataframe loaded as 'df'
    # df = pd.read_csv("your_data.csv")

    # [Mock data block just for testing the script standalone - remove in your actual code]
    np.random.seed(42)
    # models = ["llama8bbase", "llama8bft", "qwen4bbase", "qwen4bft"]
    # evaluators = ["gemini25flash", "gpt5mini"]
    # dims = ["culinary_creativity", "causal_realism", "culinary_viability"]
    # cuisines = [
    #     "French",
    #     "Brazilian",
    #     "British",
    #     "Chinese",
    #     "Indian",
    #     "Japanese",
    #     "Mexican",
    # ]

    df = pd.read_csv(r"D:\Sharanya Personal\RecipeResearch\analysis.csv")
    df = df[df["model"] != "chatgpt5mini"]
    # [End of Mock data block]

    # 2. Initialize and run
    analyzer = RecipeEvaluationAnalyzer(df)
    analyzer.run_all()
