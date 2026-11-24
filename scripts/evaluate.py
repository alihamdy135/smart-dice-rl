"""Evaluate saved agents and write episode-level CSV plus summary."""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from stable_baselines3 import DQN,PPO,A2C
from smart_dice_rl.env import SmartDiceEnv,make_board
from smart_dice_rl.baselines import shortest_path

MODELS={"DQN":DQN,"PPO":PPO,"A2C":A2C}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--episodes",type=int,default=500); ap.add_argument("--seed",type=int,default=1000); ap.add_argument("--boards",type=int,nargs="+",default=[30,50,100]); ap.add_argument("--models",default="models"); ap.add_argument("--out",default="results"); args=ap.parse_args()
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True); rows=[]
    for size in args.boards:
        count={30:(3,3),50:(5,5),100:(8,8)}.get(size,(max(1,size//12),max(1,size//12)))
        boardfile=Path(args.models)/f"board_{size}.json"
        board=json.loads(boardfile.read_text())["transitions"] if boardfile.exists() else make_board(size,*count,seed=7)
        board={int(k):int(v) for k,v in board.items()}
        for name,cls in MODELS.items():
            path=Path(args.models)/f"{name.lower()}_board_{size}.zip"
            if not path.exists(): print(f"Skipping missing model: {path}"); continue
            model=cls.load(str(path))
            for ep in range(args.episodes):
                env=SmartDiceEnv(size,board); obs,_=env.reset(seed=args.seed+ep); total=0.0
                while True:
                    action,_=model.predict(obs,deterministic=True); obs,r,term,trunc,info=env.step(int(action)); total+=r
                    if term or trunc: break
                rows.append({"algorithm":name,"board_size":size,"episode":ep,"success":info["success"],"steps":env.steps,"return":total,"seed":args.seed+ep})
                env.close()
        sp=shortest_path(size,board); print(f"Board {size}: BFS minimum moves = {len(sp) if sp else 'unreachable'}; path={sp}")
    df=pd.DataFrame(rows); df.to_csv(out/"evaluation_episodes.csv",index=False)
    if not df.empty:
        summary=df.groupby(["algorithm","board_size"]).agg(success_rate=("success","mean"),mean_steps=("steps","mean"),mean_return=("return","mean"),std_steps=("steps","std")).reset_index(); summary.to_csv(out/"summary.csv",index=False); print(summary.to_string(index=False))
if __name__=="__main__": main()
