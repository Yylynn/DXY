"""V4: A_Swap_d20 InvVol_3Y with ens50 and two entry rules."""
from src.backtest import eval_net_ret, load_backtest_inputs, simulate_r2a_variant


def daily_returns(horizon=5):
    bases, close, state, alarm, vol = load_backtest_inputs()
    brake = {5: 0, 20: 60}[horizon]
    curves = {}
    for rule in ("R2a", "R2a_Soft"):
        weights = simulate_r2a_variant(bases["InvVol_3Y"], state, alarm, rule, horizon)
        curves[rule] = eval_net_ret(weights, close, vol, cost_bps=2, brake_win=brake)
    curves["DXY"] = (close.pct_change(), None)
    return curves
