"""Train DQN, PPO and A2C on the three course board sizes."""
import argparse, json
from pathlib import Path
import gymnasium as gym
from stable_baselines3 import DQN, PPO, A2C
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.env_checker import check_env
from smart_dice_rl.env import SmartDiceEnv, make_board

ALGOS={"DQN":DQN,"PPO":PPO,"A2C":A2C}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--timesteps",type=int,default=100_000)
    ap.add_argument("--seed",type=int,default=7)
    ap.add_argument("--boards",type=int,nargs="+",default=[30,50,100])
    ap.add_argument("--out",default="models")
    args=ap.parse_args(); out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    for size in args.boards:
        count={30:(3,3),50:(5,5),100:(8,8)}.get(size,(max(1,size//12),max(1,size//12)))
        board=make_board(size,*count,seed=args.seed)
        (out/f"board_{size}.json").write_text(json.dumps({"size":size,"transitions":board},indent=2))
        check_env(SmartDiceEnv(size,board),warn=True)
        for name,cls in ALGOS.items():
            env=Monitor(SmartDiceEnv(size,board))
            kwargs={"policy":"MlpPolicy","env":env,"seed":args.seed,"verbose":1,"tensorboard_log":"logs/"}
            if name=="DQN": kwargs.update(learning_starts=1000,buffer_size=50_000,batch_size=64,exploration_fraction=0.25)
            else: kwargs.update(n_steps=128 if name=="PPO" else 32)
            model=cls(**kwargs); model.learn(total_timesteps=args.timesteps,progress_bar=False)
            model.save(out/f"{name.lower()}_board_{size}"); env.close()
if __name__=="__main__": main()
