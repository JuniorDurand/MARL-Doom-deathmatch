import os

import wandb

from .config import WANDB_PROJECT


def track_train_episode(wandb_run, rank, ep, info_run):
    if wandb_run is None:
        return

    payload = {
        "train_episode": ep,
        **{
            f"train_agent_{rank}_{k}": v
            for k, v in info_run.items()
        }
    }
    wandb_run.log(payload)


def track_eval_episode(wandb_run, rank, ep, info_run):
    if wandb_run is None:
        return

    payload = {
        "eval_episode": ep,
        **{
            f"eval_agent_{rank}_{k}": v
            for k, v in info_run.items()
        }
    }
    wandb_run.log(payload)


def save_gameplay(wandb_run, rank, path, prefix="train"):
    if wandb_run is None:
        return

    filename = os.path.basename(path)
    ep = int(filename.split("_ep")[1].split("_")[0]) if "_ep" in filename else 0
    wandb_run.log({f"{prefix}_episode": ep, f"{prefix}_gameplay_agent_{rank}": wandb.Video(path, caption=filename)})


def track_train(wandb_run, step, train_info):
    if wandb_run is None:
        return

    payload = {
        "train_step": step,
        **{
            f"train/{k}": v
            for k, v in train_info.items()
        }
    }
    wandb_run.log(payload)


def _init_wandb(cfg):
    if cfg.wandb_run_name is None:
        return
    try:
        api_key = os.getenv("WANDB_API_KEY")
        if api_key:
            wandb.login(key=api_key)
            print("Logged into W&B using WANDB_API_KEY from .env")
        else:
            print("WANDB_API_KEY not found in .env, trying default auth")
            return None

        run = wandb.init(
            project=WANDB_PROJECT,
            name=cfg.wandb_run_name,
            save_code=True,
            config=cfg,
        )
        print(f"W&B run: {wandb.run.url}")

        wandb.define_metric("train_episode")
        wandb.define_metric("train_agent_*", step_metric="train_episode")

        wandb.define_metric("eval_episode")
        wandb.define_metric("eval_agent_*", step_metric="eval_episode")

        wandb.define_metric("train_step")
        wandb.define_metric("train/*", step_metric="train_step")

        return run
    except ImportError:
        print("wandb not installed, logging disabled")


def _log_wandb_artifact(wandb_run, path: str, name: str, artifact_type: str):
    if wandb_run is None:
        return

    artifact = wandb.Artifact(name, type=artifact_type)
    artifact.add_file(str(path))
    wandb_run.log_artifact(artifact)


def track_pvp_match(wandb_run, match_tag, results):
    """Log a single match's per-agent scoreboard as a W&B table."""
    if wandb_run is None or not results:
        return

    table = wandb.Table(columns=["agent", "frags", "deaths", "reward", "episodes"])
    for r in sorted(results, key=lambda r: r["frags"], reverse=True):
        table.add_data(r["agent"], r["frags"], r["deaths"], r["reward"],
                       r.get("episodes", 0))
    wandb_run.log({f"pvp/match/{match_tag}": table})


def track_tournament(wandb_run, standings, all_vs_all, pair_records):
    """Log final tournament standings, pairwise results and all-vs-all board."""
    if wandb_run is None:
        return

    ordered = sorted(standings, key=lambda s: (s["wins"], s["frags"]), reverse=True)
    standings_table = wandb.Table(
        columns=["rank", "agent", "wins", "losses", "draws", "matches",
                 "frags", "deaths", "reward"])
    for i, s in enumerate(ordered, 1):
        standings_table.add_data(i, s["agent"], s["wins"], s["losses"],
                                 s["draws"], s["matches"], s["frags"],
                                 s["deaths"], s["reward"])

    pair_table = wandb.Table(
        columns=["match", "agent_a", "frags_a", "agent_b", "frags_b", "winner"])
    for rec in pair_records:
        pair_table.add_data(rec["match"], rec["agent_a"], rec["frags_a"],
                            rec["agent_b"], rec["frags_b"], rec["winner"])

    ava_ordered = sorted(all_vs_all, key=lambda r: r["frags"], reverse=True)
    ava_table = wandb.Table(columns=["rank", "agent", "frags", "deaths", "reward"])
    for i, r in enumerate(ava_ordered, 1):
        ava_table.add_data(i, r["agent"], r["frags"], r["deaths"], r["reward"])

    wandb_run.log({
        "tournament/standings": standings_table,
        "tournament/pairwise": pair_table,
        "tournament/all_vs_all": ava_table,
    })

    if ordered:
        wandb_run.summary["tournament/champion"] = ordered[0]["agent"]
    if ava_ordered:
        wandb_run.summary["tournament/all_vs_all_winner"] = ava_ordered[0]["agent"]


def track_pvp_image(wandb_run, key, path, caption=None):
    """Log a rendered figure (e.g. the win matrix heatmap) to W&B."""
    if wandb_run is None or path is None:
        return
    wandb_run.log({key: wandb.Image(str(path), caption=caption)})


def log_pvp_artifact(wandb_run, paths, name="pvp_results"):
    """Bundle the given files into a single versioned W&B artifact."""
    if wandb_run is None:
        return
    files = [p for p in paths if p and os.path.isfile(p)]
    if not files:
        return
    artifact = wandb.Artifact(name, type="pvp_results")
    for p in files:
        artifact.add_file(str(p))
    wandb_run.log_artifact(artifact)


