import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("training_losses.csv")

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "pdf.fonttype": 42,
})

fig, ax = plt.subplots(figsize=(6, 2))

ax.plot(df["epoch"], df["loss"], marker="o", linewidth=1.8, label="Total loss")
#ax.plot(df["epoch"], df["geo"], marker="s", linewidth=1.5, label="Geographic")
#ax.plot(df["epoch"], df["contrastive"], marker="^", linewidth=1.5, label="Contrastive")
#ax.plot(df["epoch"], df["semantic"], marker="D", linewidth=1.5, label="Semantic")

ax.set_xlabel("Epoch")
ax.set_ylabel("Loss")
ax.set_xticks(df["epoch"])
ax.set_ylim(bottom=0)

ax.grid(True, linestyle=":", alpha=0.4)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.legend(frameon=False, ncol=2)
fig.tight_layout()

fig.savefig("training_losses.png", bbox_inches="tight")
plt.show()