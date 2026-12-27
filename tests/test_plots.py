from unittest.mock import Mock

import pytest
from biosiglive import ComputeMvc, InterfaceType, OfflinePlot
import numpy as np
import matplotlib

matplotlib.use("Agg")


def test_offline_plot():
    np.random.seed(50)
    data = np.random.random((5, 20))
    OfflinePlot.multi_plot(data)


@pytest.mark.parametrize("first_choice", ["p", "b", "pr"])
def test_mvc_can_switch_back_to_raw(monkeypatch, first_choice):
    mvc = ComputeMvc(
        interface_type=InterfaceType.Custom,
        custom_interface=Mock(devices=[Mock()]),
        range_muscle=(0, 2),
        output_file="trial.bio",
    )
    raw = np.arange(40).reshape(2, 20)
    processed = raw + 1
    answers = iter([first_choice, "y", "pr", "n"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    plot = Mock()
    monkeypatch.setattr(OfflinePlot, "multi_plot", plot)

    mvc._plot_trial(raw, processed)

    assert plot.call_count == 2
    assert plot.call_args.args[0] is raw
    assert plot.call_args.kwargs["legend"] == ["Raw", "Raw"]


# TODO add test live plot
