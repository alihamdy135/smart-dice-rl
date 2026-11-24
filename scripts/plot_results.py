"""Plot training/evaluation metrics from CSV outputs."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def main():
    src=Path("results/evaluation_episodes.csv"); out=Path("results/plots"); out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(src)
    for metric,ylabel,filename in [("success","Success (0/1)","success_rate.png"),("steps","Moves per episode","moves.png"),("return","Cumulative return","returns.png")]:
        ax=df.groupby(["algorithm","board_size","episode"])[metric].mean().reset_index().pivot(index="episode",columns=["algorithm","board_size"],values=metric).rolling(25,min_periods=1).mean().plot(figsize=(10,5))
        ax.set_xlabel("Evaluation episode"); ax.set_ylabel(ylabel); ax.figure.tight_layout(); ax.figure.savefig(out/filename,dpi=160); plt.close(ax.figure)
if __name__=="__main__": main()
