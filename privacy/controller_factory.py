from privacy.adaptive_controller import select_resolution
from privacy.rl_controller import RLAgent

_rl_agent = RLAgent()

def get_resolution_controller(mode):
    """
    Returns a resolution selection function
    based on controller type.
    """

    if mode == "rule":
        return lambda leakage, loss_delta: select_resolution(leakage, loss_delta)

    elif mode == "rl":
        return _rl_agent

    elif mode == "static":
        return lambda *_: "low"

    else:
        raise ValueError("Unknown controller mode")

