"""
Generate Publication-Quality System Architecture Diagram
=========================================================
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt

FIGS_DIR = Path("paper/figures")
FIGS_DIR.mkdir(parents=True, exist_ok=True)

fig, ax = plt.subplots(figsize=(7.5, 3.8), dpi=300)
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")

# Colors
c_input = "#e1f5fe"
c_agent = "#e8f5e9"
c_engine = "#fff3e0"
c_output = "#f3e5f5"
c_border = "#37474f"

def add_box(ax, x, y, w, h, title, subtitle, color):
    rect = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.5,rounding_size=1.5",
        edgecolor=c_border,
        facecolor=color,
        linewidth=1.2,
    )
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color="#212121")
    ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center", fontsize=7.5, color="#424242", style="italic")

# 1. Patient Intake
add_box(ax, 3, 58, 22, 28, "1. Patient Encounter", "Chief Complaint & Demographics\n(Age, Sex, Initial Symptom)", c_input)

# 2. Tri-State Vectorizer
add_box(ax, 28, 58, 22, 28, "2. Tri-State Representation", "x = [Age, Sex, Confirmed, Denied]\n(992-D Tri-State Channels)", c_input)

# 3. Diagnostic Engine
add_box(ax, 53, 58, 20, 28, "3. Diagnostic Engine", "Tri-State Logistic Classifier\nP(d | E) across 49 conditions", c_engine)

# 4. Stopping Decision
add_box(ax, 76, 58, 21, 28, "4. Convergence Check", "Confidence >= 80% or\nBudget B reached?", c_output)

# 5. Interactive Loop (Below)
add_box(ax, 28, 12, 45, 32, "5. Evidence-Guided Intake Agent (Multi-Turn Inquiry Loop)",
        "a) Clinical Prerequisite Dependency Checking (Parent vs. Child)\n"
        "b) Shannon Information Gain IG(Q) = H(D) - E[H(D|Q)]\n"
        "c) Decoupled Red-Flag Safety Boost (Severity 1 & 2 Prioritization)", c_agent)

# 6. Physician Report (Bottom Right)
add_box(ax, 76, 12, 21, 32, "6. Clinical Handoff", "Physician Triage Report\n- Ranked Differential\n- ICD-10 Codes\n- 5-Tier Urgency", c_output)

# Connectors
arrow_kw = dict(arrowstyle="->", lw=1.3, color=c_border)

# 1 -> 2
ax.annotate("", xy=(28, 72), xytext=(25, 72), arrowprops=arrow_kw)
# 2 -> 3
ax.annotate("", xy=(53, 72), xytext=(50, 72), arrowprops=arrow_kw)
# 3 -> 4
ax.annotate("", xy=(76, 72), xytext=(73, 72), arrowprops=arrow_kw)
# 4 -> 5 (No, confidence < 80%)
ax.annotate("No (< 80%)", xy=(65, 44), xytext=(82, 58),
            arrowprops=dict(arrowstyle="->", lw=1.3, color="#c62828", connectionstyle="arc3,rad=-0.2"),
            fontsize=8, fontweight="bold", color="#c62828")
# 5 -> 2 (Update Evidence)
ax.annotate("Update Tri-State Evidence (Yes / No / Unknown)", xy=(35, 58), xytext=(35, 44),
            arrowprops=dict(arrowstyle="->", lw=1.3, color="#2e7d32"),
            fontsize=7.5, fontweight="bold", color="#2e7d32", ha="center")
# 4 -> 6 (Yes, confidence >= 80% or budget exhausted)
ax.annotate("Yes / Done", xy=(86, 44), xytext=(86, 58),
            arrowprops=dict(arrowstyle="->", lw=1.3, color="#1565c0"),
            fontsize=8, fontweight="bold", color="#1565c0", ha="center")

plt.tight_layout()
fig.savefig(FIGS_DIR / "fig0_system_architecture.pdf")
fig.savefig(FIGS_DIR / "fig0_system_architecture.png")
plt.close(fig)
print("Saved fig0_system_architecture.")

