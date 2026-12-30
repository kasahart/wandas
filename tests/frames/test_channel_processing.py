import json
from typing import Any
from unittest import mock

import dask.array as da
import numpy as np
import pytest
from dask.array.core import Array as DaArray
from scipy import signal

from tests.frame_helpers import channel_first_values
from wandas.core.metadata import ChannelCalibration
from wandas.frames.channel import ChannelFrame, ChannelMetadata
from wandas.frames.spectral import SpectralFrame
from wandas.processing.semantic import source_lineage, thaw_params
from wandas.processing.weighting import A_weighting
from wandas.utils.types import NDArrayReal
from wandas.utils.util import calculate_rms

_da_from_array = da.from_array

# --- Module-level deterministic test data ---
_SAMPLE_RATE: int = 16000
_rng = np.random.default_rng(42)
_DATA_2CH: np.ndarray = _rng.random((2, 16000))  # 2 channels, 1 second
_DASK_2CH: DaArray = _da_from_array(_DATA_2CH, chunks=(1, 4000))


class TestChannelProcessing:
    def setup_method(self) -> None:
        """Set up test fixtures for each test."""
        self.sample_rate: float = _SAMPLE_RATE
        self.data: np.ndarray = _DATA_2CH
        self.dask_data: DaArray = _DASK_2CH
        self.channel_frame: ChannelFrame = ChannelFrame(
            data=self.dask_data, sampling_rate=self.sample_rate, label="test_audio"
        )

    def test_high_pass_filter_passes_default_order_to_mocked_operation(self) -> None:
        """High-pass delegates with the default order and returns a Dask-backed Frame."""
        with mock.patch("wandas.processing.create_operation") as mock_create_op:
            mock_op: mock.MagicMock = mock.MagicMock()
            mock_op.process.return_value = self.dask_data
            mock_create_op.return_value = mock_op

            # Apply filter operations
            original_history_len = len(self.channel_frame.operation_history)
            result: ChannelFrame = self.channel_frame.high_pass_filter(cutoff=100)
            mock_create_op.assert_called_with("highpass_filter", self.sample_rate, cutoff=100, order=4)

            assert result is not self.channel_frame  # Pillar 1: immutability
            assert isinstance(result, ChannelFrame)
            assert isinstance(result._data, DaArray)
            # Pillar 2: operation_history grows by 1
            assert len(result.operation_history) == original_history_len + 1

    def test_low_pass_filter_passes_default_order_to_mocked_operation(self) -> None:
        """Low-pass delegates with the default order and returns a Dask-backed Frame."""
        with mock.patch("wandas.processing.create_operation") as mock_create_op:
            mock_op: mock.MagicMock = mock.MagicMock()
            mock_op.process.return_value = self.dask_data
            mock_create_op.return_value = mock_op

            # Apply filter operations
            original_history_len = len(self.channel_frame.operation_history)
            result: ChannelFrame = self.channel_frame.low_pass_filter(cutoff=5000)
            mock_create_op.assert_called_with("lowpass_filter", self.sample_rate, cutoff=5000, order=4)

            assert result is not self.channel_frame  # Pillar 1: immutability
            assert isinstance(result, ChannelFrame)
            assert isinstance(result._data, DaArray)
            # Pillar 2: operation_history grows by 1
            assert len(result.operation_history) == original_history_len + 1

    def test_band_pass_filter_passes_default_and_custom_orders_to_mocked_operation(self) -> None:
        """Band-pass delegates both default and custom orders to a mocked operation."""
        with mock.patch("wandas.processing.create_operation") as mock_create_op:
            mock_op: mock.MagicMock = mock.MagicMock()
            mock_op.process.return_value = self.dask_data
            mock_create_op.return_value = mock_op

            # Apply band-pass filter operation
            result: ChannelFrame = self.channel_frame.band_pass_filter(low_cutoff=200, high_cutoff=5000)
            mock_create_op.assert_called_with(
                "bandpass_filter",
                self.sample_rate,
                low_cutoff=200,
                high_cutoff=5000,
                order=4,
            )

            # Test with custom order
            result = self.channel_frame.band_pass_filter(low_cutoff=300, high_cutoff=3000, order=6)
            mock_create_op.assert_called_with(
                "bandpass_filter",
                self.sample_rate,
                low_cutoff=300,
                high_cutoff=3000,
                order=6,
            )

            assert result is not self.channel_frame  # Pillar 1: immutability
            assert isinstance(result, ChannelFrame)
            assert isinstance(result._data, DaArray)
            # Pillar 2: operation_history grows by 1
            assert len(result.operation_history) == len(self.channel_frame.operation_history) + 1

    def test_apply_custom_function_lazy_and_correct(self) -> None:
        """Custom apply should stay lazy until compute and return correct data."""

        func = mock.MagicMock(side_effect=lambda x, offset: x + offset)
        frame = ChannelFrame(
            data=self.dask_data,
            sampling_rate=self.sample_rate,
            channel_metadata=[{"label": "ch0", "unit": "", "extra": {}}],
        )

        result = frame.apply(func, output_shape_func=lambda shape: shape, offset=1.5)

        # Function should not run before compute
        assert func.call_count == 0

        computed = channel_first_values(result)
        # Custom apply: scalar addition — decimal=6 default (exact match)
        np.testing.assert_array_almost_equal(computed, self.data + 1.5)
        assert func.call_count == 1

    def test_apply_custom_function_lineage_callable_is_read_only(self) -> None:
        """Custom operation callable cannot be swapped before lazy compute."""
        frame = ChannelFrame(
            data=self.dask_data,
            sampling_rate=self.sample_rate,
            channel_metadata=[{"label": "ch0", "unit": "", "extra": {}}],
        )

        result = frame.apply(lambda x: x + 1.0, output_shape_func=lambda shape: shape)
        assert result.lineage is not None
        op = result.lineage.operation

        with pytest.raises(AttributeError):
            setattr(op, "func", lambda x: x * 0)

        np.testing.assert_array_equal(channel_first_values(result), self.data + 1.0)

    def test_apply_custom_function_rejects_pure_reserved_argument(self) -> None:
        frame = ChannelFrame(
            data=self.dask_data,
            sampling_rate=self.sample_rate,
            channel_metadata=[{"label": "ch0", "unit": "", "extra": {}}],
        )

        def add_for_pure_arg(x: np.ndarray, pure: bool) -> np.ndarray:
            return x + (1.0 if pure else 2.0)

        with pytest.raises(ValueError, match="Parameter name conflict"):
            frame.apply(add_for_pure_arg, output_shape_func=lambda shape: shape, pure=False)

    def test_apply_custom_function_default_execution_stays_lazy(self) -> None:
        frame = ChannelFrame(
            data=self.dask_data,
            sampling_rate=self.sample_rate,
            channel_metadata=[{"label": "ch0", "unit": "", "extra": {}}],
        )

        result = frame.apply(lambda x: x, output_shape_func=lambda shape: shape)

        assert isinstance(result._data, DaArray)
        assert result.lineage is not None
        assert result.lineage.operation is not None
        assert result.lineage.operation.operation_id == "wandas.custom.apply"
        assert result.operation_history[-1]["params"] == {}

    def test_apply_custom_function_dask_pure_controls_operation_not_history_params(self) -> None:
        frame = ChannelFrame(
            data=self.dask_data,
            sampling_rate=self.sample_rate,
            channel_metadata=[{"label": "ch0", "unit": "", "extra": {}}],
        )

        result = frame.apply(
            lambda x, user_param: x + user_param,
            output_shape_func=lambda shape: shape,
            dask_pure=False,
            user_param=1.5,
        )

        assert isinstance(result._data, DaArray)
        assert result.lineage is not None
        assert result.lineage.operation is not None
        assert thaw_params(result.lineage.operation.params) == {"user_param": 1.5}
        assert result.operation_history[-1]["params"] == {"user_param": 1.5}

    def test_apply_custom_function_params_copy_mutation_does_not_change_history_or_compute(self) -> None:
        """Custom operation params are defensive views for history and compute."""
        frame = ChannelFrame(
            data=self.dask_data,
            sampling_rate=self.sample_rate,
            channel_metadata=[{"label": "ch0", "unit": "", "extra": {}}],
        )

        result = frame.apply(lambda x, gain: x * gain, output_shape_func=lambda shape: shape, gain=2.0)
        assert result.lineage is not None
        op = result.lineage.operation
        assert op is not None
        params = thaw_params(op.params)
        params["gain"] = 0.0

        np.testing.assert_array_equal(channel_first_values(result), self.data * 2.0)
        assert result.operation_history[-1]["params"] == {"gain": 2.0}

    def test_apply_custom_function_mutating_nested_param_does_not_change_history_or_compute(self) -> None:
        """Custom functions receive per-call config snapshots for mutable kwargs."""
        frame = ChannelFrame(
            data=self.dask_data,
            sampling_rate=self.sample_rate,
            channel_metadata=[{"label": "ch0", "unit": "", "extra": {}}],
        )

        def mutating_scale(x: np.ndarray, config: dict[str, float]) -> np.ndarray:
            gain = config["gain"]
            config["gain"] = 99.0
            return x * gain

        result = frame.apply(mutating_scale, output_shape_func=lambda shape: shape, config={"gain": 2.0})

        np.testing.assert_array_equal(channel_first_values(result), self.data * 2.0)
        np.testing.assert_array_equal(channel_first_values(result), self.data * 2.0)
        assert result.operation_history[-1]["params"] == {"config": {"gain": 2.0}}

    def test_compute_scalar_metric_uses_direct_operation_kernel(self) -> None:
        """Scalar metric helpers call the concrete kernel after materializing frame data."""
        frame = ChannelFrame(data=self.dask_data, sampling_rate=self.sample_rate)

        class ChannelMean:
            def _process(self, x: NDArrayReal) -> NDArrayReal:
                return x.mean(axis=1)

        result = frame._compute_scalar_metric(ChannelMean())

        np.testing.assert_array_equal(result, np.mean(self.data, axis=1))

    def test_apply_custom_updates_history_metadata_and_labels(self) -> None:
        """
        Custom apply should update history, metadata, and labels using display name.
        """

        def fancy(x: np.ndarray, bias: float = 0.0) -> np.ndarray:
            return x + bias

        frame = ChannelFrame(
            data=self.dask_data,
            sampling_rate=self.sample_rate,
            metadata={"source": "test"},
            channel_metadata=[{"label": "sig", "unit": "V", "extra": {}}],
        )

        result = frame.apply(fancy, bias=0.0)

        # Operation history should record custom with params
        last_op = result.operation_history[-1]
        assert last_op["operation"] == "wandas.custom.apply"
        assert last_op["params"] == {"bias": 0.0}

        # Metadata should preserve user/domain keys without duplicating operation params.
        assert frame.metadata == {"source": "test"}
        assert result.metadata == {"source": "test"}

        # Channel labels should use display name from callable __name__
        assert result.labels == ["fancy(sig)", "fancy(ch1)"]

    def test_apply_custom_label_fallback_to_custom_name(self) -> None:
        """When callable lacks __name__, label should fall back to 'custom'."""

        class CallableObj:
            def __call__(self, x: np.ndarray) -> np.ndarray:
                return x

        frame = ChannelFrame(
            data=self.dask_data,
            sampling_rate=self.sample_rate,
            channel_metadata=[{"label": "sig", "unit": "", "extra": {}}],
        )

        result = frame.apply(CallableObj())
        assert result.labels == ["custom(sig)", "custom(ch1)"]

    def test_apply_with_sr_in_params(self) -> None:
        """
        Custom function can receive sr via params with different parameter name.
        """

        def needs_sr(x: np.ndarray, sr: float) -> np.ndarray:
            # Use sr parameter in calculation
            return x * (sr / 1000.0)

        frame = ChannelFrame(
            data=self.dask_data,
            sampling_rate=self.sample_rate,
            channel_metadata=[{"label": "sig", "unit": "", "extra": {}}],
        )

        # Pass sampling rate with different parameter name to avoid conflict
        result = frame.apply(needs_sr, output_shape_func=lambda shape: shape, sr=self.sample_rate)

        # Verify it computed correctly
        computed = channel_first_values(result)
        expected = self.data * (self.sample_rate / 1000.0)
        # map_blocks scalar multiply — decimal=6 default (exact match)
        np.testing.assert_array_almost_equal(computed, expected)

    def test_apply_rejects_sampling_rate_param(self) -> None:
        """apply() should reject sampling_rate in kwargs with clear error."""

        def process_with_sr(x: np.ndarray, sampling_rate: float) -> np.ndarray:
            return x * sampling_rate

        frame = ChannelFrame(
            data=self.dask_data,
            sampling_rate=self.sample_rate,
            channel_metadata=[{"label": "sig", "unit": "V", "extra": {}}],
        )

        with pytest.raises(ValueError, match=r"Parameter name conflict") as exc_info:
            frame.apply(
                process_with_sr,
                output_shape_func=lambda shape: shape,
                sampling_rate=frame.sampling_rate,
            )

        message = str(exc_info.value)
        assert "automatically provided" not in message
        assert "does not pass a sampling rate" in message
        assert "fs=frame.sampling_rate" in message

    def test_apply_domain_transition_returns_requested_frame(self) -> None:
        """apply() should support domain transitions with output_frame_class."""

        def rfft_transform(x: np.ndarray) -> np.ndarray:
            return np.fft.rfft(x, axis=-1)

        metadata = {"source": "test", "_source_file": "input.wav"}
        lineage = source_lineage([{"operation": "wandas.audio.normalize", "version": 1, "params": {}}])

        frame = ChannelFrame(
            data=self.dask_data,
            sampling_rate=self.sample_rate,
            metadata=metadata,
            lineage=lineage,
            channel_metadata=[{"label": "sig0", "unit": "V", "extra": {}}, {"label": "sig1", "unit": "V", "extra": {}}],
            label="time_signal",
        )

        result = frame.apply(
            rfft_transform,
            output_shape_func=lambda shape: (shape[0], shape[1] // 2 + 1),
            output_frame_class=SpectralFrame,
            output_frame_kwargs={"n_fft": self.data.shape[1], "window": "hann"},
        )

        assert isinstance(result, SpectralFrame)
        assert result.previous is frame
        assert result.sampling_rate == frame.sampling_rate
        assert result.n_fft == self.data.shape[1]
        assert result.window == "hann"
        assert result.label == frame.label
        assert frame.labels == ["sig0", "sig1"]
        assert result.labels == ["rfft_transform(sig0)", "rfft_transform(sig1)"]
        assert result.metadata == {"source": "test", "_source_file": "input.wav"}
        assert result.metadata["_source_file"] == "input.wav"
        assert frame.metadata["_source_file"] == "input.wav"
        assert frame.operation_history[0]["operation"] == "wandas.audio.normalize"
        assert [record["operation"] for record in result.operation_history] == [
            "wandas.audio.normalize",
            "wandas.custom.apply",
        ]
        assert result.shape == (2, self.data.shape[1] // 2 + 1)

        computed = channel_first_values(result)
        expected = np.fft.rfft(self.data, axis=-1)
        # Same np.fft.rfft algorithm — default rtol=1e-7 (exact match)
        np.testing.assert_allclose(computed, expected)

    def test_apply_domain_transition_rejects_invalid_output_frame_class(self) -> None:
        """apply() should raise a targeted error for invalid output_frame_class."""

        def identity(x: np.ndarray) -> np.ndarray:
            return x

        frame = ChannelFrame(
            data=self.dask_data,
            sampling_rate=self.sample_rate,
            channel_metadata=[{"label": "sig", "unit": "", "extra": {}}],
        )

        with pytest.raises(TypeError, match=r"Invalid output_frame_class"):
            frame.apply(
                identity,
                output_shape_func=lambda shape: shape,
                output_frame_class=dict,
            )

    def test_a_weighting_delegates_to_mocked_operation(self) -> None:
        """A-weighting requests the mocked operation and returns a ChannelFrame."""
        with mock.patch("wandas.processing.create_operation") as mock_create_op:
            mock_op = mock.MagicMock()
            mock_op.process.return_value = self.dask_data
            mock_create_op.return_value = mock_op

            # Test a_weighting
            result = self.channel_frame.a_weighting()
            mock_create_op.assert_called_with("a_weighting", self.sample_rate)
            assert isinstance(result, ChannelFrame)

    def test_a_weighting_preserves_public_frame_contract(self) -> None:
        sampling_rate = 48_000
        time = np.arange(2_048) / sampling_rate
        caller_values = np.stack(
            [
                np.sin(2 * np.pi * 440 * time),
                0.5 * np.cos(2 * np.pi * 1_200 * time),
            ]
        ).astype(np.float32)
        caller_values_before = caller_values.copy()
        source = ChannelFrame(
            data=da.from_array(caller_values, chunks=(1, 256)),
            sampling_rate=sampling_rate,
            label="measurement",
            metadata={"site": {"name": "lab-a"}, "take": 7},
            channel_metadata=[
                ChannelMetadata(
                    label="left",
                    calibration=ChannelCalibration(2.0, "Pa", 2e-5),
                    extra={"sensor": "mic-a"},
                ),
                ChannelMetadata(
                    label="right",
                    calibration=ChannelCalibration(0.5, "Pa", 1e-5),
                    extra={"sensor": "mic-b"},
                ),
            ],
            channel_ids=["mic-left", "mic-right"],
            source_time_offset=[0.25, 1.5],
        )
        source_values_before = source._data.compute(scheduler="synchronous").copy()
        source_metadata_before = source.metadata
        source_history_before = source.operation_history
        source_lineage_before = source.lineage

        result = source.a_weighting()

        assert result is not source
        assert isinstance(result._data, DaArray)
        assert result.shape == source.shape
        assert result._data.dtype == np.dtype(np.float64)
        assert result.sampling_rate == source.sampling_rate
        assert result._channel_ids == source._channel_ids == ["mic-left", "mic-right"]
        assert result.labels == ["Aw(left)", "Aw(right)"]
        assert [channel.unit for channel in result.channels] == ["Pa", "Pa"]
        assert [channel.ref for channel in result.channels] == [2e-5, 1e-5]
        assert [channel.calibration.factor for channel in result.channels] == [1.0, 1.0]
        assert [channel.extra for channel in result.channels] == [
            {"sensor": "mic-a"},
            {"sensor": "mic-b"},
        ]
        assert result.metadata == source.metadata == source_metadata_before
        np.testing.assert_array_equal(result.source_time_offset, source.source_time_offset)
        assert result.previous is source
        assert result.lineage is not None
        assert result.lineage.operation is not None
        assert result.lineage.operation.operation_id == "wandas.audio.a_weighting"
        assert result.lineage.inputs == (source.lineage,)
        assert result.operation_history == [
            {
                "operation": "wandas.audio.a_weighting",
                "version": 2,
                "params": {},
            }
        ]

        effective_values = caller_values.astype(np.float64) * np.array([[2.0], [0.5]])
        sos = A_weighting(sampling_rate, output="sos")
        expected = signal.sosfilt(sos, effective_values, axis=-1)
        np.testing.assert_array_equal(channel_first_values(result), expected)

        np.testing.assert_array_equal(caller_values, caller_values_before)
        np.testing.assert_array_equal(source._data.compute(scheduler="synchronous"), source_values_before)
        assert source.metadata == source_metadata_before
        assert source.labels == ["left", "right"]
        assert [channel.calibration.factor for channel in source.channels] == [2.0, 0.5]
        assert source.operation_history == source_history_before
        assert source.lineage is source_lineage_before

    def test_sound_level_passes_weighting_and_reference_to_mocked_operation(self) -> None:
        """Sound level delegates weighting and channel references to a mocked operation."""
        frame = ChannelFrame(
            data=self.dask_data,
            sampling_rate=self.sample_rate,
            channel_metadata=[
                {"label": "mic_left", "unit": "Pa", "extra": {}},
                {"label": "mic_right", "unit": "Pa", "extra": {}},
            ],
        )

        with mock.patch("wandas.processing.create_operation") as mock_create_op:
            mock_op = mock.MagicMock()
            mock_op.process.return_value = self.dask_data
            mock_create_op.return_value = mock_op

            result = frame.sound_level(freq_weighting="A", time_weighting="Fast")
            mock_create_op.assert_called_with(
                "sound_level",
                self.sample_rate,
                freq_weighting="A",
                time_weighting="Fast",
                dB=False,
                ref=[2e-5, 2e-5],
            )
            assert isinstance(result, ChannelFrame)

    def test_sound_level_db_output(self) -> None:
        """Test sound_level operation with dB output enabled."""
        frame = ChannelFrame(
            data=self.dask_data,
            sampling_rate=self.sample_rate,
            channel_metadata=[
                {"label": "mic_left", "unit": "Pa", "extra": {}},
                {"label": "mic_right", "unit": "Pa", "extra": {}},
            ],
        )

        with mock.patch("wandas.processing.create_operation") as mock_create_op:
            mock_op = mock.MagicMock()
            mock_op.process.return_value = self.dask_data
            mock_create_op.return_value = mock_op

            result = frame.sound_level(freq_weighting="A", time_weighting="Fast", dB=True)
            mock_create_op.assert_called_with(
                "sound_level",
                self.sample_rate,
                _calibration_scale=[1.0, 1.0],
                freq_weighting="A",
                time_weighting="Fast",
                dB=True,
                ref=[2e-5, 2e-5],
            )
            assert isinstance(result, ChannelFrame)

    @pytest.mark.parametrize("channel_metadata", [pytest.param(None, id="absent"), pytest.param([], id="empty")])
    def test_sound_level_db_without_explicit_channel_metadata_omits_ref(
        self,
        channel_metadata: list[dict[str, object]] | None,
    ) -> None:
        """sound_level(dB=True) should omit ref when channel metadata is absent or empty."""
        frame = ChannelFrame(
            data=self.dask_data,
            sampling_rate=self.sample_rate,
            channel_metadata=channel_metadata,
        )
        recorded_calls: list[dict[str, object]] = []

        from wandas.processing import create_operation as _real_create_operation

        def record_create_operation(name: str, sampling_rate: float, **kwargs: object) -> object:
            recorded_calls.append({"name": name, "sampling_rate": sampling_rate, "kwargs": kwargs})
            return _real_create_operation(name, sampling_rate, **kwargs)

        with mock.patch("wandas.processing.create_operation", side_effect=record_create_operation):
            result = frame.sound_level(dB=True)
            computed = channel_first_values(result)

        assert len(recorded_calls) == 1
        assert recorded_calls[0]["name"] == "sound_level"
        assert recorded_calls[0]["sampling_rate"] == self.sample_rate
        assert recorded_calls[0]["kwargs"] == {
            "_calibration_scale": [1.0, 1.0],
            "freq_weighting": "Z",
            "time_weighting": "Fast",
            "dB": True,
        }
        assert computed.shape == self.data.shape

    def test_abs_delegates_to_mocked_operation(self) -> None:
        """Absolute value requests the mocked operation and returns a ChannelFrame."""
        with mock.patch("wandas.processing.create_operation") as mock_create_op:
            mock_op = mock.MagicMock()
            mock_op.process.return_value = self.dask_data
            mock_create_op.return_value = mock_op

            result = self.channel_frame.abs()
            mock_create_op.assert_called_with("abs", self.sample_rate)
            assert isinstance(result, ChannelFrame)

    def test_power_passes_exponent_to_mocked_operation(self) -> None:
        """Power delegates the exponent and returns a ChannelFrame."""
        with mock.patch("wandas.processing.create_operation") as mock_create_op:
            mock_op = mock.MagicMock()
            mock_op.process.return_value = self.dask_data
            mock_create_op.return_value = mock_op

            result = self.channel_frame.power(exponent=2.0)
            mock_create_op.assert_called_with("power", self.sample_rate, exponent=2.0)
            assert isinstance(result, ChannelFrame)

    def test_sum_methods(self) -> None:
        """Test sum() methods."""
        # Test that sum method is lazy
        with mock.patch.object(DaArray, "compute") as mock_compute:
            # Call sum() - this should be lazy and not trigger computation
            sum_cf = self.channel_frame.sum()

            # Check no computation happened yet
            mock_compute.assert_not_called()

        # Verify result is the expected type
        assert isinstance(sum_cf, ChannelFrame)
        assert sum_cf.n_channels == 1
        assert sum_cf.lineage is not None
        assert sum_cf.lineage.operation.operation_id == "wandas.audio.sum"

        # Test correctness of computation result
        sum_cf = self.channel_frame.sum()
        sum_data = channel_first_values(sum_cf)
        expected_sum = self.data.sum(axis=-2, keepdims=True)
        # Direct numpy sum — decimal=6 default (exact match)
        np.testing.assert_array_almost_equal(sum_data, expected_sum)
        assert [record["operation"] for record in self.channel_frame.normalize().sum().operation_history] == [
            "wandas.audio.normalize",
            "wandas.audio.sum",
        ]

    def test_mean_methods(self) -> None:
        """Test mean() methods."""
        # Test mean method
        with mock.patch.object(DaArray, "compute") as mock_compute:
            # Call mean() - this should be lazy and not trigger computation
            mean_cf = self.channel_frame.mean()

            # Check no computation happened yet
            mock_compute.assert_not_called()

        # Verify result is the expected type
        assert isinstance(mean_cf, ChannelFrame)
        assert mean_cf.n_channels == 1
        assert mean_cf.lineage is not None
        assert mean_cf.lineage.operation.operation_id == "wandas.audio.mean"

        # Compute and check results
        mean_cf = self.channel_frame.mean()
        mean_data = channel_first_values(mean_cf)
        expected_mean = self.data.mean(axis=-2, keepdims=True)
        # Direct numpy mean — decimal=6 default (exact match)
        np.testing.assert_array_almost_equal(mean_data, expected_mean)

    @pytest.mark.parametrize("operation", ["sum", "mean"])
    def test_reduce_channels_keeps_shared_reference(self, operation: str) -> None:
        frame = self.channel_frame.with_calibration(
            [ChannelCalibration(factor=2.0, unit="V", ref=1e-3)] * self.channel_frame.n_channels
        )

        reduced = getattr(frame, operation)()

        assert reduced.channels[0].calibration == ChannelCalibration(factor=1.0, unit="V", ref=1e-3)

    @pytest.mark.parametrize(
        ("calibrations", "expected"),
        [
            pytest.param(
                [ChannelCalibration(unit="V", ref=1e-3), ChannelCalibration(unit="V", ref=1.0)],
                ChannelCalibration(unit="V", ref=1.0),
                id="same-unit-different-ref",
            ),
            pytest.param(
                [ChannelCalibration(unit="Pa"), ChannelCalibration(unit="V")],
                ChannelCalibration(unit="", ref=1.0),
                id="different-unit",
            ),
        ],
    )
    @pytest.mark.parametrize("operation", ["sum", "mean"])
    def test_reduce_channels_resets_reference_without_shared_domain(
        self, operation: str, calibrations: list[ChannelCalibration], expected: ChannelCalibration
    ) -> None:
        frame = self.channel_frame.with_calibration(calibrations)

        reduced = getattr(frame, operation)()

        assert reduced.channels[0].calibration == expected

    def test_reduce_channels_keeps_first_source_time_offset(self) -> None:
        """Channel reduction keeps the first channel's timeline, like binary arithmetic."""
        self.channel_frame = self.channel_frame.with_source_time_offset([2.0, 5.0])

        sum_cf = self.channel_frame.sum()
        mean_cf = self.channel_frame.mean()
        chained_cf = self.channel_frame.get_channel(0) + self.channel_frame.get_channel(1)

        np.testing.assert_array_equal(sum_cf.source_time_offset, np.array([2.0]))
        np.testing.assert_array_equal(mean_cf.source_time_offset, np.array([2.0]))
        np.testing.assert_array_equal(sum_cf.source_time_offset, chained_cf.source_time_offset)

    def test_reduce_channels_preserves_shared_source_time_offset(self) -> None:
        """Channel reduction preserves a shared source timeline."""
        self.channel_frame = self.channel_frame.with_source_time_offset([5.0, 5.0])

        sum_cf = self.channel_frame.sum()
        mean_cf = self.channel_frame.mean()

        np.testing.assert_array_equal(sum_cf.source_time_offset, np.array([5.0]))
        np.testing.assert_array_equal(mean_cf.source_time_offset, np.array([5.0]))

    def test_channel_difference(self) -> None:
        """Test channel_difference method."""
        # Test that channel_difference is lazy
        with mock.patch.object(DaArray, "compute") as mock_compute:
            # Call channel_difference - this should be lazy and not trigger computation
            diff_cf = self.channel_frame.channel_difference(other_channel=0)

            # Check no computation happened yet
            mock_compute.assert_not_called()

            # Verify result is the expected type
            assert isinstance(diff_cf, ChannelFrame)
            assert diff_cf.n_channels == self.channel_frame.n_channels

        # Test correctness of computation result
        diff_cf = self.channel_frame.channel_difference(other_channel=0)
        computed = channel_first_values(diff_cf)
        expected = self.data - self.data[0:1]
        # Element-wise subtraction — decimal=6 default (exact match)
        np.testing.assert_array_almost_equal(computed, expected)

        # Test that channel_difference with other_channel=0 works correctly
        diff_cf = self.channel_frame.channel_difference(other_channel="ch0")
        computed = channel_first_values(diff_cf)
        expected = self.data - self.data[0:1]
        # Element-wise subtraction — decimal=6 default (exact match)
        np.testing.assert_array_almost_equal(computed, expected)

    def test_channel_difference_preserves_each_output_source_time_offset(self) -> None:
        """Channel difference is index-wise and keeps each output channel's timeline."""
        self.channel_frame = self.channel_frame.with_source_time_offset([0.0, 5.0])

        diff_cf = self.channel_frame.channel_difference(other_channel=0)

        np.testing.assert_array_equal(diff_cf.source_time_offset, np.array([0.0, 5.0]))

    def test_channel_difference_invalid_channel(self) -> None:
        """Test invalid channel index."""
        # Test invalid channel index
        with pytest.raises(IndexError):
            self.channel_frame.channel_difference(other_channel=10)

    def test_trim(self) -> None:
        """Test the trim method."""
        # Test trimming with start and end times
        trimmed_frame = self.channel_frame.trim(start=0.1, end=0.5)
        assert isinstance(trimmed_frame, ChannelFrame)
        assert trimmed_frame.n_samples == int(0.4 * self.sample_rate)
        assert trimmed_frame.n_channels == self.channel_frame.n_channels
        np.testing.assert_array_equal(trimmed_frame.source_time_offset, np.array([0.1, 0.1]))
        np.testing.assert_array_equal(trimmed_frame.source_time[:, 0], np.array([0.1, 0.1]))

        # Test trimming with only start time
        trimmed_frame = self.channel_frame.trim(start=0.2)
        assert isinstance(trimmed_frame, ChannelFrame)
        assert trimmed_frame.n_samples == int(0.8 * self.sample_rate)
        np.testing.assert_array_equal(trimmed_frame.source_time_offset, np.array([0.2, 0.2]))

        # Test trimming with only end time
        trimmed_frame = self.channel_frame.trim(end=0.3)
        assert isinstance(trimmed_frame, ChannelFrame)
        assert trimmed_frame.n_samples == int(0.3 * self.sample_rate)

        # Non-sample-aligned trim starts report the actual sliced sample time,
        # rounded to the nearest sample (100.5 samples rounds up to 101).
        sample_data = _da_from_array(np.arange(1000, dtype=np.float64).reshape(1, -1), chunks=(1, -1))
        sample_frame = ChannelFrame(sample_data, sampling_rate=1000)
        trimmed_frame = sample_frame.trim(start=0.1005, end=0.2)
        np.testing.assert_array_equal(trimmed_frame.source_time_offset, np.array([0.101]))
        np.testing.assert_array_equal(trimmed_frame.source_time[:, 0], np.array([0.101]))

        # Test trimming with no start or end (should return the same frame)
        trimmed_frame = self.channel_frame.trim()
        assert isinstance(trimmed_frame, ChannelFrame)
        assert trimmed_frame.n_samples == self.channel_frame.n_samples

        # Test trimming with invalid start and end times
        with pytest.raises(ValueError, match=r"start must be less than or equal to end"):
            self.channel_frame.trim(start=0.5, end=0.1)

    def test_trim_history_records_public_method_params(self) -> None:
        data = np.arange(10, dtype=np.float64).reshape(1, -1)
        frame = ChannelFrame(_da_from_array(data, chunks=(1, -1)), sampling_rate=10)

        trimmed_frame = frame.trim(start=0.2, end=0.5)

        assert trimmed_frame.operation_history[-1] == {
            "operation": "wandas.frame.time_slice",
            "version": 2,
            "params": {"start": 0.2, "end": 0.5},
        }
        np.testing.assert_array_equal(channel_first_values(trimmed_frame), data[:, 2:5])
        np.testing.assert_array_equal(channel_first_values(frame), data)

    def test_trim_is_structural_time_slice_preserving_channel_state(self) -> None:
        raw = np.arange(16, dtype=np.float32).reshape(2, 8)
        frame = ChannelFrame(
            _da_from_array(raw, chunks=(1, 4)),
            sampling_rate=8,
            channel_metadata=[
                ChannelMetadata(
                    label="left",
                    calibration=ChannelCalibration(factor=2.0, unit="Pa", ref=2e-5),
                    extra={"sensor": "mic-1"},
                ),
                ChannelMetadata(
                    label="right",
                    calibration=ChannelCalibration(factor=0.5, unit="V", ref=1.0),
                    extra={"sensor": "mic-2"},
                ),
            ],
            source_time_offset=[0.25, 0.5],
        )

        with (
            mock.patch("wandas.processing.create_operation") as create_operation,
            mock.patch.object(DaArray, "compute") as compute,
        ):
            result = frame.trim(start=0.25, end=0.75)
            create_operation.assert_not_called()
            compute.assert_not_called()

        assert isinstance(result._data, DaArray)
        assert result.labels == ["left", "right"]
        assert [channel.calibration for channel in result.channels] == [
            channel.calibration for channel in frame.channels
        ]
        assert [channel.extra for channel in result.channels] == [
            {"sensor": "mic-1"},
            {"sensor": "mic-2"},
        ]
        np.testing.assert_array_equal(result.source_time_offset, np.array([0.5, 0.75]))
        expected = raw[:, 2:6] * np.array([[2.0], [0.5]])
        np.testing.assert_array_equal(channel_first_values(result), expected)
        np.testing.assert_array_equal(channel_first_values(frame), raw * np.array([[2.0], [0.5]]))

    @pytest.mark.parametrize(
        ("start", "end"),
        [
            pytest.param(-0.25, 0.75, id="negative-start"),
            pytest.param(0.0, -0.25, id="negative-end"),
        ],
    )
    def test_trim_negative_time_raises_value_error(self, start: float, end: float) -> None:
        with pytest.raises(ValueError, match=r"Trim times must be non-negative"):
            self.channel_frame.trim(start=start, end=end)

    def test_trim_out_of_range_positive_times_follow_frame_slice_bounds(self) -> None:
        raw = np.arange(8, dtype=np.float64).reshape(1, 8)
        frame = ChannelFrame(
            _da_from_array(raw, chunks=(1, 4)),
            sampling_rate=8,
            source_time_offset=0.25,
        )

        clipped_end = frame.trim(start=0.75, end=1.75)
        after_end = frame.trim(start=1.25, end=1.75)

        np.testing.assert_array_equal(channel_first_values(clipped_end), raw[:, 6:8])
        np.testing.assert_array_equal(clipped_end.source_time_offset, np.array([1.0]))
        assert after_end.n_samples == 0
        np.testing.assert_array_equal(after_end.source_time_offset, np.array([1.25]))

    def test_hpss_operations(self) -> None:
        """Test HPSS (Harmonic-Percussive Source Separation) methods."""
        with mock.patch("wandas.processing.create_operation") as mock_create_op:
            mock_op = mock.MagicMock()
            mock_op.process.return_value = self.dask_data
            mock_create_op.return_value = mock_op

            # Test HPSS methods
            result = self.channel_frame.hpss_harmonic(kernel_size=31)
            mock_create_op.assert_called_with(
                "hpss_harmonic",
                self.sample_rate,
                kernel_size=31,
                power=2,
                margin=1,
                n_fft=2048,
                hop_length=None,
                win_length=None,
                window="hann",
                center=True,
                pad_mode="constant",
            )
            assert isinstance(result, ChannelFrame)

            result = self.channel_frame.hpss_percussive(kernel_size=31)
            mock_create_op.assert_called_with(
                "hpss_percussive",
                self.sample_rate,
                kernel_size=31,
                power=2,
                margin=1,
                n_fft=2048,
                hop_length=None,
                win_length=None,
                window="hann",
                center=True,
                pad_mode="constant",
            )
            assert isinstance(result, ChannelFrame)

    def test_mix_with_positive_and_negative_snr_returns_expected_shape(self) -> None:
        """Both SNR signs produce two-channel results with the expected shape."""
        # 別のChannelFrameを作成
        signal_data = np.random.default_rng(42).random((2, 16000))
        signal_dask_data = _da_from_array(signal_data, chunks=(1, -1))
        signal_cf = ChannelFrame(signal_dask_data, self.sample_rate, label="signal")

        # ノイズデータを作成
        noise_data = np.random.default_rng(42).random((2, 16000)) * 0.1  # 小さいノイズ
        noise_dask_data = _da_from_array(noise_data, chunks=(1, -1))
        noise_cf = ChannelFrame(noise_dask_data, self.sample_rate, label="noise")

        # SNRを指定して加算
        snr_value = 10.0  # 10dBのSNR
        result = signal_cf.mix(noise_cf, snr_db=snr_value)

        # 基本的なプロパティをチェック
        assert isinstance(result, ChannelFrame)
        assert result.sampling_rate == self.sample_rate
        assert result.n_channels == 2
        assert result.n_samples == 16000

        # 演算履歴の確認 - 実装に合わせて調整
        # この部分はapply_addの実装によって異なる可能性があるため、
        # 一般的な作成チェックのみを行う
        assert len(result.operation_history) > len(signal_cf.operation_history)

        # 実際の計算をトリガー
        computed = channel_first_values(result)

        # 計算結果の型と形状を確認
        assert isinstance(computed, np.ndarray)
        assert computed.shape == (2, 16000)

        # 負のSNR値もテスト
        # 負のSNRでも結果の型と形状を確認
        neg_result = signal_cf.mix(noise_cf, snr_db=-10.0)
        neg_computed = channel_first_values(neg_result)
        assert isinstance(neg_computed, np.ndarray)
        assert neg_computed.shape == (2, 16000)

    def test_mix_merges_other_frame_lineage(self) -> None:
        """Mix preserves semantic lineage from both operands."""
        signal_cf = ChannelFrame(_da_from_array(np.ones((1, 16000)), chunks=(1, -1)), self.sample_rate)
        noise_cf = ChannelFrame(_da_from_array(np.ones((1, 16000)) * 0.1, chunks=(1, -1)), self.sample_rate)

        signal = signal_cf.normalize()
        noise = noise_cf.low_pass_filter(cutoff=1000)
        result = signal.mix(noise, snr_db=10.0)

        assert [record["operation"] for record in result.operation_history] == [
            "wandas.audio.normalize",
            "wandas.audio.lowpass_filter",
            "wandas.audio.mix",
        ]
        assert result.lineage is not None
        assert result.lineage.inputs == (signal.lineage, noise.lineage)
        assert result.previous is signal

    def test_mix_history_is_json_serializable_without_container_details(self) -> None:
        signal_cf = ChannelFrame(_da_from_array(np.ones((1, 16000)), chunks=(1, -1)), self.sample_rate)
        noise_cf = ChannelFrame(_da_from_array(np.ones((1, 16000)) * 0.1, chunks=(1, -1)), self.sample_rate)

        result = signal_cf.mix(noise_cf, snr_db=10.0)

        assert result.operation_history[-1] == {
            "operation": "wandas.audio.mix",
            "version": 1,
            "params": {"snr_db": 10.0},
        }
        json.dumps(result.operation_history)
        json.dumps(dict(result.metadata))
        assert result.lineage is not None
        assert result.lineage.operation is not None
        assert [binding.kind for binding in result.lineage.operation.bindings] == ["frame", "frame"]

    def test_mix_rejects_other_with_more_channels(self) -> None:
        signal = ChannelFrame(_da_from_array(np.ones((1, 16000)), chunks=(1, -1)), self.sample_rate)
        noise = ChannelFrame(_da_from_array(np.ones((2, 16000)) * 0.1, chunks=(1, -1)), self.sample_rate)

        with pytest.raises(ValueError, match=r"mix channel count"):
            signal.mix(noise, snr_db=6.0)

    def test_mix_allows_mono_other_for_multichannel_signal(self) -> None:
        signal_data = np.ones((2, 16000), dtype=np.float64)
        signal = ChannelFrame(_da_from_array(signal_data, chunks=(1, -1)), self.sample_rate)
        noise = ChannelFrame(_da_from_array(np.ones((1, 16000)) * 0.1, chunks=(1, -1)), self.sample_rate)

        result = signal.mix(noise, snr_db=6.0)

        assert result.n_channels == 2
        assert channel_first_values(result).shape == signal_data.shape

    def test_mix_preserves_subclass_and_lineage(self) -> None:
        class LegacyChannelFrame(ChannelFrame):
            def __init__(
                self,
                data,
                sampling_rate,
                label=None,
                metadata=None,
                channel_metadata=None,
                channel_ids=None,
                previous=None,
                source_time_offset=0.0,
                lineage=None,
            ):
                super().__init__(
                    data=data,
                    sampling_rate=sampling_rate,
                    label=label,
                    metadata=metadata,
                    channel_metadata=channel_metadata,
                    channel_ids=channel_ids,
                    previous=previous,
                    source_time_offset=source_time_offset,
                    lineage=lineage,
                )

        signal_cf = LegacyChannelFrame(_da_from_array(np.ones((1, 16000)), chunks=(1, -1)), self.sample_rate)
        noise_cf = ChannelFrame(_da_from_array(np.ones((1, 16000)) * 0.1, chunks=(1, -1)), self.sample_rate)

        noise = noise_cf.low_pass_filter(cutoff=1000)
        result = signal_cf.mix(noise, snr_db=10.0)

        assert isinstance(result, LegacyChannelFrame)
        assert result.operation_history[-1]["operation"] == "wandas.audio.mix"
        assert result.lineage is not None
        assert result.lineage.inputs == (signal_cf.lineage, noise.lineage)

    def test_mix_with_snr_numpy_array(self) -> None:
        """mix accepts NumPy inputs without recording the container backend."""
        signal_data = np.ones((2, 16000), dtype=np.float64)
        signal_cf = ChannelFrame(_da_from_array(signal_data, chunks=(1, -1)), self.sample_rate, label="signal")
        noise_data = np.full((2, 16000), 0.1, dtype=np.float64)
        snr_db = 6.0

        result = signal_cf.mix(noise_data, snr_db=snr_db)

        assert isinstance(result, ChannelFrame)
        assert result.sampling_rate == self.sample_rate
        assert result.n_channels == 2
        assert result.n_samples == 16000
        assert result.operation_history[-1] == {
            "operation": "wandas.audio.mix",
            "version": 1,
            "params": {"snr_db": snr_db},
        }
        assert result.lineage is not None
        assert result.lineage.inputs[1] is None
        computed = channel_first_values(result)
        added_noise = computed - signal_data
        added_noise_rms = calculate_rms(added_noise)

        assert np.all(added_noise_rms > 0)
        actual_snr = 20 * np.log10(calculate_rms(signal_data) / added_noise_rms)

        # atol=1e-3: SNR estimation from computed noise has small float64 rounding
        np.testing.assert_allclose(actual_snr, np.full_like(actual_snr, snr_db), atol=1e-3)

    def test_mix_with_snr_matches_formula_and_two_parent_lineage(self) -> None:
        """Frame SNR mix records both parent branches and applies the requested ratio."""
        t = np.linspace(0, 1, 16000, endpoint=False)
        clean = np.sin(2 * np.pi * 440 * t).reshape(1, -1)
        noise = np.cos(2 * np.pi * 880 * t).reshape(1, -1)
        signal_cf = ChannelFrame(_da_from_array(clean, chunks=(1, -1)), self.sample_rate)
        noise_cf = ChannelFrame(_da_from_array(noise, chunks=(1, -1)), self.sample_rate)

        signal = signal_cf.normalize()
        noise_branch = noise_cf.low_pass_filter(cutoff=1200)
        result = signal.mix(noise_branch, snr_db=6.0)

        clean_input = channel_first_values(signal)
        noise_input = channel_first_values(noise_branch)
        desired_noise_rms = calculate_rms(clean_input) / (10 ** (6.0 / 20))
        expected = clean_input + noise_input * (desired_noise_rms / calculate_rms(noise_input))

        np.testing.assert_allclose(channel_first_values(result), expected)
        assert result.operation_history[-1] == {
            "operation": "wandas.audio.mix",
            "version": 1,
            "params": {"snr_db": 6.0},
        }
        assert result.lineage is not None
        assert result.lineage.inputs == (signal.lineage, noise_branch.lineage)

    def test_mix_shared_lineage_history_lists_shared_branch_once(self) -> None:
        data = _da_from_array(np.linspace(0.1, 1.0, 16000).reshape(1, -1), chunks=(1, -1))
        base = ChannelFrame(data, self.sample_rate)
        shared = base.normalize()
        signal = shared.low_pass_filter(cutoff=3000)
        noise = shared.high_pass_filter(cutoff=300)

        result = signal.mix(noise, snr_db=3.0)

        operations = [record["operation"] for record in result.operation_history]
        assert operations == [
            "wandas.audio.normalize",
            "wandas.audio.lowpass_filter",
            "wandas.audio.highpass_filter",
            "wandas.audio.mix",
        ]
        assert result.lineage is not None
        assert result.lineage.inputs == (signal.lineage, noise.lineage)
        assert signal.lineage is not None
        assert noise.lineage is not None
        assert signal.lineage.inputs[0] is noise.lineage.inputs[0]

    def test_mix_rejects_scalar(self) -> None:
        """Mix has one signal-input contract; scalar arithmetic uses operators."""
        with pytest.raises(TypeError, match=r"ChannelFrame, NumPy array, or Dask array"):
            self.channel_frame.mix(0.25)  # ty: ignore[invalid-argument-type]

    def test_mix_invalid_type_raises_type_error(self) -> None:
        """Unsupported mix inputs raise a targeted TypeError."""
        with pytest.raises(TypeError, match=r"ChannelFrame, NumPy array, or Dask array"):
            self.channel_frame.mix([1, 2, 3], snr_db=6.0)  # ty: ignore[invalid-argument-type]

    def test_mix_with_snr_pads_short_numpy_array(self) -> None:
        """Directional pad alignment extends a short NumPy signal with zeros."""
        signal_data = np.ones((2, 16000), dtype=np.float64)
        signal_cf = ChannelFrame(_da_from_array(signal_data, chunks=(1, -1)), self.sample_rate, label="signal")
        short_noise = np.full((2, 8000), 0.1, dtype=np.float64)
        snr_db = 3.0

        result = signal_cf.mix(short_noise, align="pad", snr_db=snr_db)

        assert isinstance(result, ChannelFrame)
        assert result.n_samples == signal_cf.n_samples

        computed = channel_first_values(result)
        added_noise = computed - signal_data
        added_noise_rms = calculate_rms(added_noise)

        assert np.all(added_noise_rms > 0)
        actual_snr = 20 * np.log10(calculate_rms(signal_data) / added_noise_rms)

        np.testing.assert_allclose(
            actual_snr, np.full_like(actual_snr, snr_db), atol=1e-3
        )  # SNR estimation noise floor
        assert np.all(computed[:, :8000] > 1.0)
        np.testing.assert_allclose(computed[:, 8000:], 1.0)  # Exact: zero-padded region unchanged

    def test_mix_with_directional_length_alignment(self) -> None:
        """Mix pads shorter inputs and truncates longer inputs explicitly."""
        # 標準の長さのフレーム（self.channel_frame）
        # 長さが標準フレームよりも短いフレーム（切り詰め必要）
        short_data = np.random.default_rng(42).random((2, 8000))  # 半分の長さ
        short_dask_data = _da_from_array(short_data, chunks=(1, 2000))
        short_cf = ChannelFrame(short_dask_data, self.sample_rate, label="short_audio")

        # 長さが標準フレームよりも長いフレーム（パディング必要）
        long_data = np.random.default_rng(42).random((2, 24000))  # 1.5倍の長さ
        long_dask_data = _da_from_array(long_data, chunks=(1, -1))
        long_cf = ChannelFrame(long_dask_data, self.sample_rate, label="long_audio")

        # 短いフレームを標準フレームに加算（パディングが必要）
        result_short = self.channel_frame.mix(short_cf, align="pad")
        computed_short = channel_first_values(result_short)

        # 結果の形状が元のフレームと同じであることを確認
        assert computed_short.shape == self.data.shape

        # 短いフレーム部分は加算され、残りは元のフレームのままであることを確認
        expected_short = self.data.copy()
        expected_short[:, : short_data.shape[1]] = expected_short[:, : short_data.shape[1]] + short_data
        # Pad + add — decimal=6 default (exact element-wise arithmetic)
        np.testing.assert_array_almost_equal(computed_short, expected_short)

        # 長いフレームを標準フレームに加算（切り詰めが必要）
        result_long = self.channel_frame.mix(long_cf, align="truncate")
        computed_long = channel_first_values(result_long)

        # 結果の形状が元のフレームと同じであることを確認
        assert computed_long.shape == self.data.shape

        # 元のフレームと同じ長さだけ長いフレームを切り詰めて加算されることを確認
        expected_long = self.data + long_data[:, : self.data.shape[1]]
        # Truncate + add — decimal=6 default (exact element-wise arithmetic)
        np.testing.assert_array_almost_equal(computed_long, expected_long)

    def test_rms_trend_passes_defaults_and_channel_refs_to_mocked_operation(self) -> None:
        """RMS trend delegates explicit options and channel-derived references."""
        with mock.patch("wandas.processing.create_operation") as mock_create_op:
            mock_op = mock.MagicMock()
            mock_op.process.return_value = self.dask_data
            mock_create_op.return_value = mock_op

            # 通常呼び出し（1行が長くならないように分割）
            result = self.channel_frame.rms_trend(frame_length=1024, hop_length=256, dB=True, Aw=True)
            mock_create_op.assert_called_with(
                "rms_trend",
                self.sample_rate,
                _calibration_scale=[1.0, 1.0],
                frame_length=1024,
                hop_length=256,
                ref=[1, 1],
                dB=True,
                Aw=True,
            )
            assert isinstance(result, ChannelFrame)

            # _channel_metadata から ref を取得するケース
            frame = self.channel_frame
            frame._channel_metadata = [
                ChannelMetadata(label="ch0", unit="", ref=0.5, extra={}),
                ChannelMetadata(label="ch1", unit="", ref=1.0, extra={}),
            ]
            result2 = frame.rms_trend()
            mock_create_op.assert_called_with(
                "rms_trend",
                self.sample_rate,
                frame_length=2048,
                hop_length=512,
                ref=[0.5, 1.0],
                dB=False,
                Aw=False,
            )
            assert isinstance(result2, ChannelFrame)

    def _set_processing_contract_metadata(self) -> None:
        self.channel_frame = self.channel_frame.with_label("test_label").with_metadata({"foo": "bar"}, replace=True)
        self.channel_frame._channel_metadata = [
            ChannelMetadata(label="test_ch0", unit="", ref=1.0, extra={"foo": 123}),
            ChannelMetadata(label="test_ch1", unit="Pa", extra={"bar": "baz"}),
        ]

    @staticmethod
    def _assert_derived_frame_contract(
        result: ChannelFrame,
        base: ChannelFrame,
        *,
        operation_key: str,
        expected_sampling_rate: float,
    ) -> None:
        assert result is not base
        assert isinstance(result._data, DaArray)
        assert result.sampling_rate == expected_sampling_rate
        assert result.label == base.label
        assert result.metadata == base.metadata
        assert len(result._channel_metadata) == len(base._channel_metadata)
        for result_metadata, base_metadata in zip(
            result._channel_metadata,
            base._channel_metadata,
            strict=True,
        ):
            if result_metadata.unit == "Pa":
                assert result_metadata.ref == 2e-5
            assert base_metadata.label in result_metadata.label
        assert len(result.operation_history) == len(base.operation_history) + 1
        assert result.operation_history[-1]["operation"].endswith(operation_key)
        assert result.previous is base

    @pytest.mark.parametrize(
        ("method_name", "kwargs", "operation_key", "metadata_updates", "expected_sampling_rate"),
        [
            pytest.param(
                "rms_trend",
                {"frame_length": 1_024, "hop_length": 256},
                "rms_trend",
                {"sampling_rate": _SAMPLE_RATE / 256},
                _SAMPLE_RATE / 256,
                id="rms-trend",
            ),
            pytest.param("high_pass_filter", {"cutoff": 100}, "highpass_filter", {}, _SAMPLE_RATE, id="high-pass"),
            pytest.param("low_pass_filter", {"cutoff": 5_000}, "lowpass_filter", {}, _SAMPLE_RATE, id="low-pass"),
            pytest.param(
                "band_pass_filter",
                {"low_cutoff": 200, "high_cutoff": 5_000},
                "bandpass_filter",
                {},
                _SAMPLE_RATE,
                id="band-pass",
            ),
            pytest.param(
                "band_stop_filter",
                {"low_cutoff": 200, "high_cutoff": 5_000},
                "bandstop_filter",
                {},
                _SAMPLE_RATE,
                id="band-stop",
            ),
            pytest.param("a_weighting", {}, "a_weighting", {}, _SAMPLE_RATE, id="a-weighting"),
            pytest.param("abs", {}, "abs", {}, _SAMPLE_RATE, id="absolute"),
            pytest.param("power", {"exponent": 2.0}, "power", {}, _SAMPLE_RATE, id="power"),
            pytest.param("fix_length", {"length": 10_000}, "fix_length", {}, _SAMPLE_RATE, id="fix-length"),
            pytest.param(
                "resampling",
                {"target_sr": 8_000},
                "resampling",
                {"sampling_rate": 8_000},
                8_000,
                id="resampling",
            ),
        ],
    )
    def test_processing_method_preserves_frame_contract(
        self,
        method_name: str,
        kwargs: dict[str, Any],
        operation_key: str,
        metadata_updates: dict[str, Any],
        expected_sampling_rate: float,
    ) -> None:
        self._set_processing_contract_metadata()
        with mock.patch("wandas.processing.create_operation") as create_operation:
            operation = mock.MagicMock()
            operation.process.return_value = self.dask_data
            operation.get_metadata_updates.return_value = metadata_updates
            create_operation.return_value = operation

            result = getattr(self.channel_frame, method_name)(**kwargs)

        self._assert_derived_frame_contract(
            result,
            self.channel_frame,
            operation_key=operation_key,
            expected_sampling_rate=expected_sampling_rate,
        )


class TestSamplingRateUpdates:
    """Integration tests for sampling rate updates via metadata."""

    def setup_method(self) -> None:
        """Set up test fixtures."""
        self.sample_rate = 44100
        t = np.linspace(0, 1, self.sample_rate, endpoint=False)
        signal = np.array([0.1 * np.sin(2 * np.pi * 440 * t)])
        self.dask_data = _da_from_array(signal, chunks=(1, -1))
        self.frame = ChannelFrame(data=self.dask_data, sampling_rate=self.sample_rate)

    def test_loudness_zwtv_updates_sampling_rate(self) -> None:
        """Test that loudness_zwtv correctly updates sampling rate."""
        loudness = self.frame.loudness_zwtv(field_type="free")

        # Sampling rate should be updated to 500 Hz (2ms time steps)
        assert loudness.sampling_rate == 500.0
        assert loudness.sampling_rate != self.sample_rate

    def test_rms_trend_updates_sampling_rate(self) -> None:
        """Test that rms_trend correctly updates sampling rate."""
        hop_length = 512
        rms = self.frame.rms_trend(hop_length=hop_length)

        # Sampling rate should be updated based on hop_length
        expected_sr = self.sample_rate / hop_length
        assert np.isclose(rms.sampling_rate, expected_sr)
        assert rms.sampling_rate != self.sample_rate

    def test_resampling_updates_sampling_rate(self) -> None:
        """Test that resampling correctly updates sampling rate."""
        target_sr = 16000
        resampled = self.frame.resampling(target_sr=target_sr)

        # Sampling rate should be updated to target_sr
        assert resampled.sampling_rate == target_sr
        assert resampled.sampling_rate != self.sample_rate

    def test_operations_without_metadata_updates_preserve_sampling_rate(
        self,
    ) -> None:
        """Test that operations without metadata updates preserve sampling rate."""
        # Operations that don't change sampling rate
        filtered = self.frame.low_pass_filter(cutoff=1000)
        a_weighted = self.frame.a_weighting()
        power_op = self.frame.power(exponent=2.0)

        # Sampling rate should remain unchanged
        assert filtered.sampling_rate == self.sample_rate
        assert a_weighted.sampling_rate == self.sample_rate
        assert power_op.sampling_rate == self.sample_rate

    def test_chained_operations_with_sampling_rate_updates(self) -> None:
        """Test chained operations that update sampling rate."""
        # Chain operations: filter -> a_weighting -> rms_trend
        hop_length = 512
        result = self.frame.low_pass_filter(cutoff=5000).a_weighting().rms_trend(hop_length=hop_length)

        # Final sampling rate should reflect rms_trend's update
        expected_sr = self.sample_rate / hop_length
        assert np.isclose(result.sampling_rate, expected_sr)


class TestRoughnessOperations:
    """Test roughness calculation operations."""

    def setup_method(self) -> None:
        """Set up test fixtures for each test."""
        # Create a test signal (1 second at 44100 Hz)
        self.sample_rate: float = 44100.0
        duration: float = 1.0
        t = np.linspace(0, duration, int(self.sample_rate * duration))

        # Create a signal with modulated amplitude (roughness stimuli)
        carrier_freq = 1000.0  # 1 kHz carrier
        mod_freq = 70.0  # 70 Hz modulation (creates roughness)
        signal = np.sin(2 * np.pi * carrier_freq * t) * (1 + 0.5 * np.sin(2 * np.pi * mod_freq * t))

        self.data: np.ndarray = signal.reshape(1, -1)  # 1 channel
        self.dask_data: DaArray = _da_from_array(self.data, chunks=(1, 4410))
        self.frame: ChannelFrame = ChannelFrame(
            data=self.dask_data,
            sampling_rate=self.sample_rate,
            label="roughness_test",
        )

    def test_roughness_dw_basic(self) -> None:
        """Test basic roughness_dw calculation."""
        result = self.frame.roughness_dw(overlap=0.5)

        # Check that result is a ChannelFrame
        assert isinstance(result, ChannelFrame)

        # Check that data shape is reduced (time-varying roughness)
        # Note: mono signals are squeezed by ChannelFrame.data property to 1D
        assert result.data.ndim in (1, 2)
        n_time_points = result.data.shape[0] if result.data.ndim == 1 else result.data.shape[1]
        original_samples = self.frame.data.shape[0] if self.frame.data.ndim == 1 else self.frame.data.shape[1]
        assert n_time_points < original_samples  # Reduced time points

        # Check that sampling rate is updated
        # For overlap=0.5 with 200ms windows, sampling rate should be ~10 Hz
        assert result.sampling_rate < self.sample_rate
        # Check the public semantic operation history.
        assert len(result.operation_history) == 1
        first_op = result.operation_history[0]
        assert first_op["operation"] == "wandas.audio.roughness_dw"
        assert first_op["params"]["overlap"] == 0.5

    def test_roughness_dw_different_overlap(self) -> None:
        """Test roughness_dw with different overlap values."""
        result_overlap_0 = self.frame.roughness_dw(overlap=0.0)
        result_overlap_05 = self.frame.roughness_dw(overlap=0.5)

        # Higher overlap should result in more time points
        n_time_0 = result_overlap_0.data.shape[0] if result_overlap_0.data.ndim == 1 else result_overlap_0.data.shape[1]
        n_time_05 = (
            result_overlap_05.data.shape[0] if result_overlap_05.data.ndim == 1 else result_overlap_05.data.shape[1]
        )
        assert n_time_05 > n_time_0

        # Sampling rates should be different
        assert result_overlap_05.sampling_rate > result_overlap_0.sampling_rate

    def test_roughness_dw_validates_overlap(self) -> None:
        """Test that roughness_dw validates overlap parameter."""
        with pytest.raises(ValueError, match="overlap must be in"):
            self.frame.roughness_dw(overlap=1.5)

        with pytest.raises(ValueError, match="overlap must be in"):
            self.frame.roughness_dw(overlap=-0.1)

    def test_roughness_dw_spec_basic(self) -> None:
        """Test basic roughness_dw_spec calculation."""
        from mosqito.sq_metrics import roughness_dw as roughness_dw_mosqito

        from wandas.frames.roughness import RoughnessFrame

        result = self.frame.roughness_dw_spec(overlap=0.5)

        # Check that result is a RoughnessFrame
        assert isinstance(result, RoughnessFrame)

        # Check dimensions
        # Mono signal: (47, n_time), Multi-channel: (n_channels, 47, n_time)
        assert result.data.ndim == 2  # (n_bark_bands, n_time) for mono
        assert result.data.shape[0] == 47  # 47 Bark bands
        assert result.data.shape[1] > 0  # Time points

        # Check bark_axis
        assert len(result.bark_axis) == 47
        assert result.bark_axis[0] == pytest.approx(0.5, abs=0.1)
        assert result.bark_axis[-1] == pytest.approx(23.5, abs=0.1)

        # Check properties
        assert result.n_bark_bands == 47
        assert result.overlap == 0.5
        assert len(result.time) == result.n_time_points
        # Check the public semantic operation history.
        assert len(result.operation_history) == 1
        first_op = result.operation_history[0]
        assert first_op["operation"] == "wandas.audio.roughness_dw_spec"
        assert result.lineage is not None
        assert result.lineage.operation is not None
        assert result.lineage.operation.operation_id == "wandas.audio.roughness_dw_spec"

        # Compare with MoSQITo direct calculation
        computed_data = result.data
        _, r_spec_direct, _, _ = roughness_dw_mosqito(self.data[0], self.sample_rate, overlap=0.5)
        np.testing.assert_array_equal(
            computed_data,
            r_spec_direct,
            err_msg="Specific roughness values differ from MoSQITo calculation",
        )

    def test_roughness_dw_spec_preserves_persisted_display_history(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        class FakeRoughnessSpecOperation:
            name = "roughness_dw_spec"
            params = {"overlap": 0.5}

            def process(self, data: DaArray) -> DaArray:
                return da.ones((data.shape[0], 47, 2), chunks=(1, 47, 2))

            def get_metadata_updates(self) -> dict[str, object]:
                return {"sampling_rate": 10.0, "bark_axis": np.linspace(0.5, 23.5, 47)}

            def to_params(self) -> dict[str, float]:
                return {"overlap": 0.5}

        def fake_create_operation(operation_name: str, sampling_rate: float, **params: object) -> object:
            assert operation_name == "roughness_dw_spec"
            assert sampling_rate == self.sample_rate
            assert params == {"overlap": 0.5}
            return FakeRoughnessSpecOperation()

        monkeypatch.setattr(
            "wandas.frames.mixins.channel_processing_mixin.create_operation",
            fake_create_operation,
        )
        frame = ChannelFrame(
            data=_da_from_array(np.ones((1, 16)), chunks=(1, -1)),
            sampling_rate=self.sample_rate,
            lineage=source_lineage([{"operation": "loaded", "version": 1, "params": {}}]),
        )

        result = frame.roughness_dw_spec(overlap=0.5)

        assert [record["operation"] for record in result.operation_history] == [
            "loaded",
            "wandas.audio.roughness_dw_spec",
        ]

    def test_roughness_dw_spec_plot(self) -> None:
        """Test that roughness_dw_spec plot method works."""
        import matplotlib.pyplot as plt

        result = self.frame.roughness_dw_spec(overlap=0.5)

        # Should not raise an error
        ax = result.plot()
        assert ax is not None

        plt.close("all")

    def test_roughness_consistency(self) -> None:
        """Test that roughness_dw and roughness_dw_spec are consistent."""
        roughness = self.frame.roughness_dw(overlap=0.5)
        roughness_spec = self.frame.roughness_dw_spec(overlap=0.5)

        # Time points should match
        n_time_roughness = roughness.data.shape[0] if roughness.data.ndim == 1 else roughness.data.shape[1]
        assert n_time_roughness == roughness_spec.n_time_points

        # Total roughness should approximately equal 0.25 * sum(R_spec)
        # R = 0.25 * sum(R_spec) according to Daniel & Weber
        # roughness_spec.data: (47, n_time) for mono
        total_from_spec = 0.25 * roughness_spec.data.sum(axis=0)
        total_direct = roughness.data

        # They should be close (allowing for numerical differences)
        np.testing.assert_allclose(
            total_direct.flatten(), total_from_spec.flatten(), rtol=0.1, atol=0.01
        )  # Welch PSD estimation variance vs direct computation

    def test_roughness_multi_channel(self) -> None:
        """Test roughness calculation with multi-channel signal."""
        # Create 2-channel signal
        data_2ch = np.vstack([self.data, self.data * 0.8])
        dask_data_2ch: DaArray = _da_from_array(data_2ch, chunks=(1, 4410))
        frame_2ch: ChannelFrame = ChannelFrame(
            data=dask_data_2ch,
            sampling_rate=self.sample_rate,
            label="roughness_2ch",
        )

        # Test roughness_dw
        roughness = frame_2ch.roughness_dw(overlap=0.5)
        # Multi-channel data is NOT squeezed
        assert roughness.data.ndim == 2
        assert roughness.data.shape[0] == 2  # 2 channels

        # Test roughness_dw_spec
        roughness_spec = frame_2ch.roughness_dw_spec(overlap=0.5)
        assert roughness_spec.data.ndim == 3
        assert roughness_spec.data.shape[0] == 2  # 2 channels
        assert roughness_spec.data.shape[1] == 47  # 47 Bark bands


def test_roughness_dw_spec_preserves_source_channel_metadata_and_sets_its_unit() -> None:
    data = np.random.default_rng(123).random((2, 16000))
    frame = ChannelFrame(
        data=_da_from_array(data, chunks=(1, 4000)),
        sampling_rate=_SAMPLE_RATE,
        channel_metadata=[
            ChannelMetadata(label="left", unit="Pa", ref=0.25, extra={"gain": 10}),
            ChannelMetadata(label="right", unit="V", ref=0.5, extra={"gain": 20}),
        ],
        channel_ids=["left-id", "right-id"],
        source_time_offset=3.25,
    )

    result = frame.roughness_dw_spec(overlap=0.5)

    assert result.data.ndim == 3
    assert result.data.shape[0] == 2
    assert result.data.shape[1] == 47
    np.testing.assert_array_equal(result.source_time_offset, np.array([3.25, 3.25]))
    assert result._channel_ids == ["left-id", "right-id"]
    assert result.channels[0].label == "left"
    assert result.channels[0].unit == "asper/Bark"
    assert result.channels[0].ref == 1.0
    assert result.channels[0].calibration.level == "none"
    assert result.channels[0].extra == {"gain": 10}
    assert result.channels[1].label == "right"
    assert result.channels[1].unit == "asper/Bark"
    assert result.channels[1].ref == 1.0
    assert result.channels[1].extra == {"gain": 20}


def test_roughness_dw_spec_keeps_user_metadata_unchanged() -> None:
    frame = ChannelFrame(
        data=_da_from_array(np.random.default_rng(7).random((1, 16000)), chunks=(1, -1)),
        sampling_rate=_SAMPLE_RATE,
        metadata={"part": "A1"},
    )

    result = frame.roughness_dw_spec(overlap=0.25)

    assert result.metadata == {"part": "A1"}
    assert result.overlap == 0.25
    assert result.operation_history[-1]["params"] == {"overlap": 0.25}
    assert frame.metadata == {"part": "A1"}


# --- Tests for channel_processing_mixin coverage gaps ---


def test_get_ref_values_uses_defaults_after_empty_metadata_assignment() -> None:
    """Assigning empty metadata restores default references for both channels."""
    cf = ChannelFrame.from_numpy(np.random.default_rng(42).random((2, 100)), sampling_rate=1000)
    cf._channel_metadata = []  # The setter restores one default entry per channel.
    result = cf._get_ref_values()
    assert result == [1.0, 1.0]


def test_reduce_channels_unsupported_op_raises() -> None:
    """_reduce_channels raises ValueError for unsupported operation (line 313)."""
    cf = ChannelFrame.from_numpy(np.random.default_rng(42).random((2, 100)), sampling_rate=1000)
    with pytest.raises(ValueError, match="Unsupported reduction operation"):
        cf._reduce_channels("median")


def test_roughness_dw_spec_missing_bark_axis() -> None:
    """roughness_dw_spec raises ValueError when bark_axis is absent from metadata (line 899)."""
    from unittest.mock import MagicMock

    cf = ChannelFrame.from_numpy(np.random.default_rng(42).random((1, 100)), sampling_rate=48000)

    mock_op = MagicMock()
    mock_op.process.return_value = _da_from_array(np.random.default_rng(42).random((47, 10)), chunks=(47, 10))
    mock_op.get_metadata_updates.return_value = {"sampling_rate": 100.0}  # no bark_axis key

    with mock.patch("wandas.frames.mixins.channel_processing_mixin.create_operation", return_value=mock_op):
        with pytest.raises(ValueError, match="bark_axis"):
            cf.roughness_dw_spec()
