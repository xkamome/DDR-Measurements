"""
DDR Measurement System — IRT Difficulty Estimation Engine

Uses Item Response Theory to jointly estimate:
  • Player skill (θ) — one value per player per model
  • Song difficulty (d) — one value per song per model

From multi-player score data, with 3icecream tiers as Bayesian priors.

─── Mathematical Models ───────────────────────────────────────────────

1. Binary AAA Model (1PL IRT with prior):
     P(AAA | θ, d) = σ(θ − d_aaa)
   Estimates d_aaa = the difficulty to achieve AAA (≥ 999,000).

2. Binary Pass Model (1PL IRT with prior):
     P(pass | θ, d) = σ(θ − d_pass)
   Estimates d_pass = the difficulty to simply clear the chart.

3. Continuous Score Model:
     logit(score / 1M) = θ_score − d_score + ε
   Uses ALL score information (not just pass/fail thresholds).

─── Algorithm: EM with MAP Estimation ─────────────────────────────────

  Initialise:
    d_j  ← 3icecream abs_diff (level + tier_fraction)  [prior]
    θ_i  ← average abs_diff of songs where player achieved the target

  Repeat until convergence:
    E-step:  θ_i ← MLE of each player's skill given current {d_j}
    M-step:  d_j ← MAP of each song's difficulty given current {θ_i}
             (MAP = MLE + Gaussian prior from 3icecream)

  1-D optimisation uses Newton-Raphson — no scipy needed.

─── Prior ─────────────────────────────────────────────────────────────

  d_j ~ Normal(d_j_3icecream, σ²_prior)

  When few players have scored a song, the prior dominates (3icecream).
  When many players have, the data dominates.
  σ_prior controls the trust: smaller = more trust in 3icecream.
"""

import math
from collections import defaultdict


# ── Utility ───────────────────────────────────────────────────────────

def sigmoid(x: float) -> float:
    if x > 500:
        return 1.0
    if x < -500:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def logit(p: float) -> float:
    p = max(1e-8, min(1 - 1e-8, p))
    return math.log(p / (1 - p))


# ── Newton-Raphson Solvers ────────────────────────────────────────────

def _estimate_theta_binary(outcomes: list[tuple[float, int]],
                           theta_init: float = 10.0,
                           max_steps: int = 30,
                           reg: float = 0.01) -> float:
    """
    Regularised MLE for a player's θ given binary outcomes.

    outcomes: list of (d_j, y_j) where y_j ∈ {0, 1}
    reg:      L2 regularisation strength (prevents divergence on separation)
    Returns:  θ that maximises log-likelihood − reg*(θ−θ_init)²/2
    """
    if not outcomes:
        return theta_init
    # Edge case: complete separation → clamp
    all_y = [y for _, y in outcomes]
    all_d = [d for d, _ in outcomes]
    if all(y == 1 for y in all_y):
        return max(all_d) + 2.0
    if all(y == 0 for y in all_y):
        return min(all_d) - 2.0

    theta = theta_init
    for _ in range(max_steps):
        grad = 0.0
        hess = 0.0
        for d_j, y_j in outcomes:
            p = sigmoid(theta - d_j)
            grad += (y_j - p)
            hess -= p * (1 - p)
        # L2 regularisation
        grad -= reg * (theta - theta_init)
        hess -= reg
        if abs(hess) < 1e-12:
            break
        step = grad / hess
        # Clamp step size to prevent wild jumps
        step = max(-3.0, min(3.0, step))
        theta -= step
        # Clamp theta to reasonable DDR range
        theta = max(-5.0, min(25.0, theta))
        if abs(step) < 1e-6:
            break
    return theta


def _estimate_diff_binary(outcomes: list[tuple[float, int]],
                          d_prior: float,
                          prior_sigma: float = 2.0,
                          d_init: float | None = None,
                          max_steps: int = 30) -> tuple[float, float]:
    """
    MAP estimate of song difficulty d given player outcomes.

    outcomes:    list of (θ_i, y_i) where y_i ∈ {0, 1}
    d_prior:     3icecream abs_diff (prior mean)
    prior_sigma: prior std dev (controls trust in 3icecream)
    Returns:     (d_map, standard_error)
    """
    if not outcomes:
        return d_prior, prior_sigma

    prior_prec = 1.0 / (prior_sigma ** 2)   # prior precision
    d = d_init if d_init is not None else d_prior

    for _ in range(max_steps):
        grad = 0.0
        hess = 0.0
        for theta_i, y_i in outcomes:
            p = sigmoid(theta_i - d)
            grad += -(y_i - p)                  # = p - y_i
            hess -= p * (1 - p)
        # Add prior terms
        grad += (d - d_prior) * prior_prec
        hess -= prior_prec

        if abs(hess) < 1e-12:
            break
        step = grad / hess
        step = max(-3.0, min(3.0, step))       # clamp step
        d -= step
        d = max(-5.0, min(25.0, d))            # clamp range
        if abs(step) < 1e-6:
            break

    # Standard error from Fisher information
    se = math.sqrt(-1.0 / hess) if hess < -1e-12 else prior_sigma
    return d, se


def _estimate_theta_continuous(scores: list[tuple[float, float]],
                               theta_init: float = 10.0) -> float:
    """
    MLE for θ under the continuous model:
      z_ij = logit(score_ij / 1M) = θ − d_j + ε

    Closed-form solution: θ = mean(z_ij + d_j)

    scores: list of (d_j, score_ratio_j)  where score_ratio ∈ (0, 1)
    """
    if not scores:
        return theta_init
    values = []
    for d_j, score_ratio in scores:
        z = logit(score_ratio)
        values.append(z + d_j)
    return sum(values) / len(values)


def _estimate_diff_continuous(scores: list[tuple[float, float]],
                              d_prior: float,
                              prior_sigma: float = 2.0) -> tuple[float, float]:
    """
    MAP estimate of d under continuous model with prior.

    scores: list of (θ_i, score_ratio_i)
    d = (n/σ²_data * d_data + 1/σ²_prior * d_prior) / (n/σ²_data + 1/σ²_prior)
    """
    if not scores:
        return d_prior, prior_sigma

    # Data-based estimate: d = θ − z, so d_data = mean(θ_i − z_i)
    residuals = []
    for theta_i, score_ratio in scores:
        z = logit(score_ratio)
        residuals.append(theta_i - z)
    d_data = sum(residuals) / len(residuals)

    # Estimate data variance
    if len(residuals) > 1:
        var_data = sum((r - d_data) ** 2 for r in residuals) / (len(residuals) - 1)
    else:
        var_data = prior_sigma ** 2

    n = len(scores)
    prior_prec = 1.0 / (prior_sigma ** 2)
    data_prec = n / max(var_data, 0.01)

    # Weighted average (posterior mean)
    d_map = (data_prec * d_data + prior_prec * d_prior) / (data_prec + prior_prec)
    se = math.sqrt(1.0 / (data_prec + prior_prec))
    return d_map, se


# ── Main IRT Engine ───────────────────────────────────────────────────

class IRTEngine:
    """
    Item Response Theory engine for DDR difficulty estimation.

    Usage:
        engine = IRTEngine(prior_sigma=2.0)
        result = engine.fit(
            observations=[(player_id, song_id, score, is_aaa, is_pass), ...],
            seed_difficulties={song_id: abs_diff, ...},
            max_iter=50
        )
    """

    def __init__(self, prior_sigma: float = 2.0):
        """
        prior_sigma: controls trust in 3icecream seed data.
            1.0 = high trust (3icecream is very reliable)
            2.0 = moderate trust (default)
            5.0 = low trust (mostly data-driven)
        """
        self.prior_sigma = prior_sigma

    def fit(self,
            observations: list[dict],
            seed_difficulties: dict[str, float],
            max_iter: int = 50,
            tol: float = 1e-4,
            verbose: bool = True) -> dict:
        """
        Run the EM algorithm to estimate player skills and song difficulties.

        Parameters
        ----------
        observations : list of dict
            Each dict has keys:
              player_id, song_id, score (0-1M), is_aaa (0/1), is_pass (0/1)
        seed_difficulties : dict
            {song_id: abs_diff} from 3icecream tier data
        max_iter : int
            Maximum EM iterations
        tol : float
            Convergence threshold for parameter changes

        Returns
        -------
        dict with keys:
            'player_skills'  : {player_id: {model: theta}}
            'difficulties'   : {song_id: {model: (d, se, n_obs)}}
            'iterations'     : number of EM iterations run
            'converged'      : bool
        """
        # ── Index observations ────────────────────────────────────
        # player → [(song_id, score, is_aaa, is_pass)]
        by_player = defaultdict(list)
        # song → [(player_id, score, is_aaa, is_pass)]
        by_song = defaultdict(list)

        for obs in observations:
            pid = obs["player_id"]
            sid = obs["song_id"]
            by_player[pid].append(obs)
            by_song[sid].append(obs)

        players = list(by_player.keys())
        songs = list(by_song.keys())

        if verbose:
            print(f"  IRT Engine: {len(players)} players, {len(songs)} songs, "
                  f"{len(observations)} observations")

        # ── Initialise difficulties from seed ─────────────────────
        d_aaa = {}
        d_pass = {}
        d_score = {}
        for sid in songs:
            seed = seed_difficulties.get(sid)
            if seed is not None:
                d_aaa[sid] = seed
                d_pass[sid] = seed - 3.0  # pass is typically much easier
                d_score[sid] = seed
            else:
                # No seed: use average of all seed values as fallback
                avg_seed = sum(seed_difficulties.values()) / len(seed_difficulties)
                d_aaa[sid] = avg_seed
                d_pass[sid] = avg_seed - 3.0
                d_score[sid] = avg_seed

        # ── Initialise player skills ──────────────────────────────
        theta_aaa = {}
        theta_pass = {}
        theta_score = {}
        for pid in players:
            obs_list = by_player[pid]
            # AAA skill: average abs_diff of songs with AAA
            aaa_diffs = [d_aaa[o["song_id"]] for o in obs_list if o["is_aaa"]]
            noaaa_diffs = [d_aaa[o["song_id"]] for o in obs_list if not o["is_aaa"]]
            if aaa_diffs and noaaa_diffs:
                theta_aaa[pid] = (max(aaa_diffs) + min(noaaa_diffs)) / 2
            elif aaa_diffs:
                theta_aaa[pid] = max(aaa_diffs) + 1.0
            else:
                theta_aaa[pid] = min(d_aaa[o["song_id"]] for o in obs_list) - 1.0

            # Pass skill
            pass_diffs = [d_pass[o["song_id"]] for o in obs_list if o["is_pass"]]
            nopass_diffs = [d_pass[o["song_id"]] for o in obs_list if not o["is_pass"]]
            if pass_diffs and nopass_diffs:
                theta_pass[pid] = (max(pass_diffs) + min(nopass_diffs)) / 2
            elif pass_diffs:
                theta_pass[pid] = max(pass_diffs) + 1.0
            else:
                theta_pass[pid] = min(d_pass[o["song_id"]] for o in obs_list) - 1.0

            # Score skill (continuous)
            score_data = [(d_score[o["song_id"]], o["score"] / 1_000_000)
                          for o in obs_list if o["score"] is not None and o["score"] > 0]
            theta_score[pid] = _estimate_theta_continuous(score_data)

        # ── EM iterations ─────────────────────────────────────────
        converged = False
        iteration = 0

        for iteration in range(1, max_iter + 1):
            old_d_aaa = dict(d_aaa)
            old_d_pass = dict(d_pass)
            old_theta_aaa = dict(theta_aaa)

            # ── E-step: update player skills ──────────────────────
            for pid in players:
                obs_list = by_player[pid]

                # AAA model — anchor to score-model θ as init
                aaa_outcomes = [(d_aaa[o["song_id"]], o["is_aaa"])
                                for o in obs_list
                                if o["song_id"] in d_aaa]
                theta_aaa[pid] = _estimate_theta_binary(
                    aaa_outcomes, theta_init=theta_score.get(pid, theta_aaa[pid]))

                # Pass model — anchor to score-model θ as init
                pass_outcomes = [(d_pass[o["song_id"]], o["is_pass"])
                                 for o in obs_list
                                 if o["song_id"] in d_pass]
                theta_pass[pid] = _estimate_theta_binary(
                    pass_outcomes, theta_init=theta_score.get(pid, theta_pass[pid]))

                # Score model (closed form)
                score_data = [(d_score[o["song_id"]], o["score"] / 1_000_000)
                              for o in obs_list
                              if o["score"] is not None and o["score"] > 0
                              and o["song_id"] in d_score]
                if score_data:
                    theta_score[pid] = _estimate_theta_continuous(
                        score_data, theta_init=theta_score[pid])

            # ── M-step: update song difficulties ──────────────────
            for sid in songs:
                obs_list = by_song[sid]
                seed = seed_difficulties.get(sid)
                if seed is None:
                    seed = d_aaa.get(sid, 15.0)

                # AAA model — use d_score as anchor for init
                aaa_data = [(theta_aaa[o["player_id"]], o["is_aaa"])
                            for o in obs_list
                            if o["player_id"] in theta_aaa]
                if aaa_data:
                    d_aaa[sid], _ = _estimate_diff_binary(
                        aaa_data, d_prior=seed,
                        prior_sigma=self.prior_sigma,
                        d_init=d_score.get(sid, d_aaa[sid]))

                # Pass model — anchor similarly
                pass_data = [(theta_pass[o["player_id"]], o["is_pass"])
                             for o in obs_list
                             if o["player_id"] in theta_pass]
                if pass_data:
                    d_pass[sid], _ = _estimate_diff_binary(
                        pass_data, d_prior=seed - 3.0,
                        prior_sigma=self.prior_sigma,
                        d_init=d_score.get(sid, d_pass[sid]) - 3.0)

                # Score model
                score_data = [(theta_score[o["player_id"]], o["score"] / 1_000_000)
                              for o in obs_list
                              if o["score"] is not None and o["score"] > 0
                              and o["player_id"] in theta_score]
                if score_data:
                    d_score[sid], _ = _estimate_diff_continuous(
                        score_data, d_prior=seed,
                        prior_sigma=self.prior_sigma)

            # ── Re-centre binary models to score-model scale ─────
            # 1PL binary model has an identifiability issue: θ and d
            # can drift together. Fix by anchoring the mean of d_aaa
            # to the mean of d_score (which is well-identified).
            if songs:
                common = [s for s in songs if s in d_score and s in d_aaa]
                if common:
                    mean_aaa = sum(d_aaa[s] for s in common) / len(common)
                    mean_score = sum(d_score[s] for s in common) / len(common)
                    shift_aaa = mean_aaa - mean_score
                    for s in songs:
                        if s in d_aaa:
                            d_aaa[s] -= shift_aaa
                    for p in players:
                        theta_aaa[p] -= shift_aaa

                common_p = [s for s in songs if s in d_score and s in d_pass]
                if common_p:
                    mean_pass = sum(d_pass[s] for s in common_p) / len(common_p)
                    mean_score_p = sum(d_score[s] for s in common_p) / len(common_p)
                    shift_pass = mean_pass - (mean_score_p - 3.0)
                    for s in songs:
                        if s in d_pass:
                            d_pass[s] -= shift_pass
                    for p in players:
                        theta_pass[p] -= shift_pass

            # ── Check convergence ─────────────────────────────────
            max_d_change = max(
                (abs(d_aaa[s] - old_d_aaa[s]) for s in songs if s in old_d_aaa),
                default=0)
            max_t_change = max(
                (abs(theta_aaa[p] - old_theta_aaa[p]) for p in players
                 if p in old_theta_aaa),
                default=0)

            if verbose and iteration % 10 == 0:
                print(f"    Iter {iteration}: max Δd={max_d_change:.6f}, "
                      f"max Δθ={max_t_change:.6f}")

            if max_d_change < tol and max_t_change < tol:
                converged = True
                if verbose:
                    print(f"    Converged at iteration {iteration}")
                break

        if verbose and not converged:
            print(f"    Did not converge after {max_iter} iterations "
                  f"(Δd={max_d_change:.6f})")

        # ── Compute final standard errors & observation counts ────
        difficulties_out = {}
        for sid in songs:
            obs_list = by_song[sid]
            seed = seed_difficulties.get(sid)
            n_obs = len(obs_list)

            # Recompute SE for final values
            aaa_data = [(theta_aaa[o["player_id"]], o["is_aaa"])
                        for o in obs_list if o["player_id"] in theta_aaa]
            _, se_aaa = _estimate_diff_binary(
                aaa_data, d_prior=seed or d_aaa[sid],
                prior_sigma=self.prior_sigma, d_init=d_aaa[sid])

            pass_data = [(theta_pass[o["player_id"]], o["is_pass"])
                         for o in obs_list if o["player_id"] in theta_pass]
            _, se_pass = _estimate_diff_binary(
                pass_data, d_prior=(seed or d_pass[sid]) - 3.0,
                prior_sigma=self.prior_sigma, d_init=d_pass[sid])

            score_data = [(theta_score[o["player_id"]], o["score"] / 1_000_000)
                          for o in obs_list
                          if o["score"] is not None and o["score"] > 0
                          and o["player_id"] in theta_score]
            _, se_score = _estimate_diff_continuous(
                score_data, d_prior=seed or d_score[sid],
                prior_sigma=self.prior_sigma)

            # Confidence: 0-1 scale (1 = very confident)
            # Based on n_obs and SE: more observations → lower SE → higher confidence
            confidence = 1.0 - min(1.0, se_aaa / self.prior_sigma)

            difficulties_out[sid] = {
                "d_aaa": round(d_aaa[sid], 4),
                "se_aaa": round(se_aaa, 4),
                "d_pass": round(d_pass[sid], 4),
                "se_pass": round(se_pass, 4),
                "d_score": round(d_score[sid], 4),
                "se_score": round(se_score, 4),
                "confidence": round(confidence, 4),
                "n_observations": n_obs,
                "seed_difficulty": seed,
            }

        player_skills = {}
        for pid in players:
            player_skills[pid] = {
                "theta_aaa": round(theta_aaa[pid], 4),
                "theta_pass": round(theta_pass[pid], 4),
                "theta_score": round(theta_score[pid], 4),
                "n_scores": len(by_player[pid]),
            }

        return {
            "player_skills": player_skills,
            "difficulties": difficulties_out,
            "iterations": iteration,
            "converged": converged,
        }


# ── Performance Calculator ────────────────────────────────────────────

def compute_player_performance(score: int, d_score: float,
                               theta_score: float) -> float:
    """
    How well did this player do on this song, given the IRT-estimated
    difficulty and their own skill?

    Returns a z-score-like value:
      > 0 = outperformed expectation
      0   = exactly on model prediction
      < 0 = underperformed
    """
    if score is None or score <= 0:
        return 0.0
    z_actual = logit(score / 1_000_000)
    z_expected = theta_score - d_score
    return z_actual - z_expected


def performance_label(perf: float) -> str:
    if perf >= 3.0:  return "Exceptional"
    if perf >= 1.5:  return "Great"
    if perf >= 0.5:  return "Good"
    if perf >= -0.5: return "Average"
    if perf >= -1.5: return "Below Avg"
    if perf >= -3.0: return "Struggling"
    return "Very Hard"


# ── Self-test ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("IRT Engine — synthetic test")
    print("=" * 50)

    import random
    random.seed(42)

    # Generate synthetic data: 30 players, 20 songs
    n_players = 30
    n_songs = 20
    true_skills = [10 + i * 0.3 for i in range(n_players)]  # 10 to 18.7
    true_diffs = [10 + i * 0.5 for i in range(n_songs)]      # 10 to 19.5
    seed_diffs = {f"song_{j}": true_diffs[j] + random.gauss(0, 0.3)
                  for j in range(n_songs)}

    observations = []
    for i in range(n_players):
        for j in range(n_songs):
            p_aaa = sigmoid(true_skills[i] - true_diffs[j])
            is_aaa = 1 if random.random() < p_aaa else 0
            # Generate score: higher skill-diff gap → higher score
            score_logit = (true_skills[i] - true_diffs[j]) + random.gauss(0, 0.5)
            score = int(sigmoid(score_logit) * 1_000_000)
            score = min(1_000_000, max(0, score))
            is_pass = 1 if score > 500_000 else 0
            observations.append({
                "player_id": f"player_{i}",
                "song_id": f"song_{j}",
                "score": score,
                "is_aaa": is_aaa,
                "is_pass": is_pass,
            })

    engine = IRTEngine(prior_sigma=2.0)
    result = engine.fit(observations, seed_diffs, max_iter=50)

    print(f"\n  Converged: {result['converged']} ({result['iterations']} iters)")

    print(f"\n  Player skills (true → estimated):")
    for i in range(n_players):
        pid = f"player_{i}"
        sk = result["player_skills"][pid]
        print(f"    {pid}: θ_true={true_skills[i]:.1f}  "
              f"θ_aaa={sk['theta_aaa']:.2f}  "
              f"θ_score={sk['theta_score']:.2f}")

    print(f"\n  Song difficulties (true → estimated, first 10):")
    for j in range(10):
        sid = f"song_{j}"
        d = result["difficulties"][sid]
        print(f"    {sid}: d_true={true_diffs[j]:.1f}  "
              f"d_aaa={d['d_aaa']:.2f}  "
              f"d_score={d['d_score']:.2f}  "
              f"SE={d['se_aaa']:.3f}  "
              f"conf={d['confidence']:.2f}")
