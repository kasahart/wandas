from typing import Any, cast
from unittest import mock

# filepath: wandas/core/test_spectral_frame.py
import dask.array as da
import numpy as np
import pandas as pd
import pytest
from dask.array.core import Array as DaArray

from wandas.core.metadata import ChannelMetadata
from wandas.frames.channel import ChannelFrame
from wandas.frames.spectral import SpectralFrame
from wandas.processing.semantic import source_lineage
from wandas.utils.types import NDArrayComplex, NDArrayReal

# Reference to dask array functions
_da_from_array = da.from_array

# --- Module-level deterministic test constants ---
_SAMPLING_RATE: int = 44100
_N_FFT: int = 1024
_WINDOW: str = "hann"
_SHAPE: tuple[int, int] = (2, _N_FFT // 2 + 1)


# Helper function to create complex test data
def create_complex_data(shape: tuple[int, ...], seed: int = 42) -> NDArrayComplex:
    """Create deterministic complex test data with the given shape.

    Uses a fixed seed so results are reproducible across runs.
    """
    rng = np.random.default_rng(seed)
    real_part = rng.random(shape)
    imag_part = rng.random(shape)
    return real_part + 1j * imag_part


class TestSpectralFrame:
    """Tests for the SpectralFrame class"""

    def setup_method(self) -> None:
        """Set up test fixtures for each test"""
        # Create complex test data for 2 channels
        self.complex_data: NDArrayComplex = create_complex_data(_SHAPE)
        # 遅延実行に対応したデータ構造の使用
        self.data: DaArray = _da_from_array(self.complex_data, chunks=(1, -1))

        # Create channel metadata
        self.channel_metadata: list[ChannelMetadata] = [
            ChannelMetadata(label="ch1", ref=1.0),
            ChannelMetadata(label="ch2", ref=1.0),
        ]

        # Create SpectralFrame instance
        self.frame: SpectralFrame = SpectralFrame(
            data=self.data,
            sampling_rate=_SAMPLING_RATE,
            n_fft=_N_FFT,
            window=_WINDOW,
            label="test_frame",
            metadata={"test": "metadata"},
            channel_metadata=self.channel_metadata,
        )

    def test_constructor_retains_default_and_explicit_analysis_parameters(self) -> None:
        """Test initialization with different parameters"""
        # Test with minimal required parameters
        minimal_frame: SpectralFrame = SpectralFrame(data=self.data, sampling_rate=_SAMPLING_RATE, n_fft=_N_FFT)
        assert minimal_frame.sampling_rate == _SAMPLING_RATE
        assert minimal_frame.n_fft == _N_FFT
        assert minimal_frame.window == "hann"  # Default value

        # Test with all parameters
        assert self.frame.sampling_rate == _SAMPLING_RATE
        assert self.frame.n_fft == _N_FFT
        assert self.frame.window == _WINDOW
        assert self.frame.label == "test_frame"
        assert self.frame.metadata == {"test": "metadata"}

    def test_1d_input_has_single_channel_public_shape(self) -> None:
        """A 1D input exposes the single-channel public shape."""
        # Create 1D complex data
        shape_1d: tuple[int] = (_N_FFT // 2 + 1,)
        complex_data_1d: NDArrayComplex = create_complex_data(shape_1d)
        # Use a single frequency-axis chunk because the input is 1-D before the
        # frame reshapes it into the standard single-channel 2-D representation.
        data_1d: DaArray = _da_from_array(complex_data_1d, chunks=(-1,))

        # Create frame with 1D data
        frame_1d: SpectralFrame = SpectralFrame(data=data_1d, sampling_rate=_SAMPLING_RATE, n_fft=_N_FFT)

        # Check the public shape.
        assert frame_1d.shape == (_N_FFT // 2 + 1,)

    def test_reject_high_dim_data(self) -> None:
        """Test that >2D data raises ValueError"""
        # Create 3D complex data
        shape_3d: tuple[int, int, int] = (2, 3, _N_FFT // 2 + 1)
        complex_data_3d: NDArrayComplex = create_complex_data(shape_3d)
        data_3d: DaArray = _da_from_array(complex_data_3d, chunks=(1, -1, -1))

        # Check that creating frame with 3D data raises ValueError
        with pytest.raises(ValueError):
            SpectralFrame(data=data_3d, sampling_rate=_SAMPLING_RATE, n_fft=_N_FFT)

    @pytest.mark.parametrize("n_bins", [_N_FFT // 2, _N_FFT // 2 + 2])
    def test_reject_noncanonical_frequency_bin_count(self, n_bins: int) -> None:
        """SpectralFrame requires the complete canonical one-sided spectrum."""
        data = _da_from_array(
            create_complex_data((1, n_bins)),
            chunks=(1, -1),
        )

        with pytest.raises(ValueError, match="Invalid frequency bin count"):
            SpectralFrame(data=data, sampling_rate=_SAMPLING_RATE, n_fft=_N_FFT)

    def test_win_length_defaults_to_n_fft_and_survives_derivation(self) -> None:
        assert self.frame.win_length == _N_FFT

        short = SpectralFrame(data=self.data, sampling_rate=_SAMPLING_RATE, n_fft=_N_FFT, win_length=100)

        assert short.win_length == 100
        assert (short * 2).win_length == 100
        numpy_length = SpectralFrame(
            data=self.data, sampling_rate=_SAMPLING_RATE, n_fft=_N_FFT, win_length=cast(Any, np.int64(100))
        )
        assert type(numpy_length.win_length) is int

    def test_arithmetic_rejects_different_window_lengths(self) -> None:
        short = ChannelFrame.from_numpy(np.ones((1, 4)), 8.0).fft(n_fft=8, window="boxcar")
        full = ChannelFrame.from_numpy(np.ones((1, 8)), 8.0).fft(n_fft=8, window="boxcar")

        with pytest.raises(ValueError, match="Spectral window length mismatch"):
            _ = short + full
        with pytest.raises(ValueError, match="Spectral window length mismatch"):
            _ = full + short
        assert (short * 2).win_length == 4

    def test_arithmetic_rejects_window_mismatch(self) -> None:
        """Band levels and the inverse depend on the window, so mixed windows are rejected."""
        source = ChannelFrame.from_numpy(np.ones((1, 8)), 8.0)
        boxcar = source.fft(window="boxcar")
        hann = source.fft(window="hann")

        with pytest.raises(ValueError, match="Spectral window mismatch"):
            _ = boxcar + hann
        with pytest.raises(ValueError, match="Spectral window mismatch"):
            _ = hann + boxcar

    @pytest.mark.parametrize("win_length", [0, _N_FFT + 1, 2.0, True])
    def test_constructor_rejects_invalid_win_length(self, win_length: Any) -> None:
        with pytest.raises(ValueError, match="Invalid win_length for SpectralFrame"):
            SpectralFrame(data=self.data, sampling_rate=_SAMPLING_RATE, n_fft=_N_FFT, win_length=win_length)

    @pytest.mark.parametrize("n_fft", [0, -8])
    def test_constructor_rejects_nonpositive_fft_state(self, n_fft: int) -> None:
        data = _da_from_array(create_complex_data((1, 1)), chunks=(1, -1))

        with pytest.raises(ValueError, match="Invalid n_fft for SpectralFrame"):
            SpectralFrame(data=data, sampling_rate=_SAMPLING_RATE, n_fft=n_fft)

    def test_property_magnitude(self) -> None:
        """Test magnitude property"""
        magnitude: NDArrayReal = self.frame.magnitude
        # 結果を評価するために .compute() を呼び出している
        expected: NDArrayReal = np.abs(self.data.compute())
        # Direct numpy equivalent — default rtol=1e-7 (exact match expected)
        np.testing.assert_allclose(magnitude, expected)

    def test_property_phase(self) -> None:
        """Test phase property"""
        phase: NDArrayReal = self.frame.phase
        expected: NDArrayReal = np.angle(self.data.compute())
        # Direct numpy equivalent — default rtol=1e-7 (exact match expected)
        np.testing.assert_allclose(phase, expected)

    def test_property_unwrapped_phase(self) -> None:
        """Test unwrapped_phase property"""
        unwrapped_phase: NDArrayReal = self.frame.unwrapped_phase
        expected: NDArrayReal = np.unwrap(np.angle(self.data.compute()))
        # Direct numpy equivalent — default rtol=1e-7 (exact match expected)
        np.testing.assert_allclose(unwrapped_phase, expected)

    def test_property_power(self) -> None:
        """Test power property"""
        power: NDArrayReal = self.frame.power
        expected: NDArrayReal = np.abs(self.data.compute()) ** 2
        # Direct numpy equivalent — default rtol=1e-7 (exact match expected)
        np.testing.assert_allclose(power, expected)

    def test_property_db(self) -> None:
        """Test dB property"""
        db: NDArrayReal = self.frame.dB
        mag: NDArrayReal = np.abs(self.data.compute())
        ref_values: NDArrayReal = np.array([ch.ref for ch in self.channel_metadata])
        expected: NDArrayReal = 20 * np.log10(np.maximum(mag / ref_values[:, np.newaxis], 1e-12))
        # Direct numpy equivalent — default rtol=1e-7 (exact match expected)
        np.testing.assert_allclose(db, expected)

    def test_property_dba(self) -> None:
        """Test dBA property"""
        with mock.patch("wandas.frames.mixins.spectral_properties_mixin.a_weighting_db") as mock_a_weighting:
            mock_weights: NDArrayReal = np.ones_like(self.frame.freqs)
            mock_a_weighting.return_value = mock_weights

            dba: NDArrayReal = self.frame.dBA

            mock_a_weighting.assert_called_once()
            np.testing.assert_array_equal(mock_a_weighting.call_args[1]["frequencies"], self.frame.freqs)

            expected: NDArrayReal = self.frame.dB + mock_weights
            np.testing.assert_allclose(dba, expected)

    def test_property_n_channels(self) -> None:
        """Test _n_channels property"""
        assert self.frame._n_channels == 2

    def test_property_freqs(self) -> None:
        """Test freqs property"""
        freqs: NDArrayReal = self.frame.freqs
        expected: NDArrayReal = np.fft.rfftfreq(_N_FFT, 1.0 / _SAMPLING_RATE)
        # Frequency axis from np.fft.rfftfreq — default rtol (exact match)
        np.testing.assert_allclose(freqs, expected)

    def test_binary_op_with_spectral_frame(self) -> None:
        """Test addition with another SpectralFrame."""
        other_data: DaArray = _da_from_array(create_complex_data(_SHAPE), chunks=(1, -1))
        other_frame: SpectralFrame = SpectralFrame(
            data=other_data,
            sampling_rate=_SAMPLING_RATE,
            n_fft=_N_FFT,
            window=_WINDOW,
            label="other_frame",
            channel_metadata=self.channel_metadata,
        )

        symbol: str = "+"
        result: SpectralFrame = self.frame + other_frame

        # Pillar 1: immutability and Dask laziness
        assert result is not self.frame
        assert isinstance(result._data, DaArray)
        assert isinstance(result, SpectralFrame)
        assert result.sampling_rate == _SAMPLING_RATE
        assert result.n_fft == _N_FFT
        assert result.window == _WINDOW
        assert result.label == f"({self.frame.label} {symbol} {other_frame.label})"

        # 結果を評価するために .compute() を呼び出している
        expected_data: NDArrayComplex = (self.data + other_data).compute()
        np.testing.assert_allclose(result.data, expected_data)

    def test_binary_op_with_scalar(self) -> None:
        """Test multiplication by a scalar."""
        scalar: float = 2.0

        symbol: str = "*"
        result: SpectralFrame = self.frame * scalar

        # Pillar 1: immutability and Dask laziness
        assert result is not self.frame
        assert isinstance(result._data, DaArray)
        assert isinstance(result, SpectralFrame)
        assert result.label == f"({self.frame.label} {symbol} {scalar})"

        expected_data: NDArrayComplex = (self.data * scalar).compute()
        np.testing.assert_allclose(result.data, expected_data)

    def test_binary_op_with_complex(self) -> None:
        """Test multiplication by a complex number."""
        complex_val: complex = 2.0 + 1.0j

        result: SpectralFrame = self.frame * complex_val

        assert isinstance(result, SpectralFrame)
        assert f"complex({complex_val.real}, {complex_val.imag})" in result.label

    def test_binary_op_with_numpy_array(self) -> None:
        """Test multiplication by a NumPy array."""
        np_array: NDArrayReal = np.ones(_SHAPE)

        result: SpectralFrame = self.frame * np_array

        assert isinstance(result, SpectralFrame)
        assert "ndarray" in result.label

    def test_binary_op_with_dask_array(self) -> None:
        """Test multiplication by a Dask array."""
        dask_arr: DaArray = _da_from_array(np.ones(_SHAPE), chunks=(1, -1))

        result: SpectralFrame = self.frame * dask_arr

        assert isinstance(result, SpectralFrame)
        assert "dask.array" in result.label

    def test_binary_op_with_other_type(self) -> None:
        """Public binary operators reject unsupported operand types."""

        class CustomType:
            pass

        with pytest.raises(TypeError):
            _ = self.frame + CustomType()  # ty: ignore[unsupported-operator]

    def test_plot_delegates_default_and_custom_arguments_to_strategy(self) -> None:
        """The plot strategy is mocked; this checks delegation and its returned axis."""
        with mock.patch("wandas.visualization.plotting.create_operation") as mock_create_op:
            mock_plot_strategy: Any = mock.MagicMock()
            mock_create_op.return_value = mock_plot_strategy
            mock_ax: Any = mock.MagicMock()
            mock_plot_strategy.plot.return_value = mock_ax

            # Test with default parameters
            result: Any = self.frame.plot()
            mock_create_op.assert_called_once_with("frequency")
            # Check that plot was called with the frame and the new explicit parameters
            call_kwargs = mock_plot_strategy.plot.call_args[1]
            assert call_kwargs["ax"] is None
            assert call_kwargs["title"] is None
            assert call_kwargs["overlay"] is False
            assert call_kwargs["Aw"] is False
            assert result is mock_ax

            # Reset mocks and test with custom parameters
            mock_create_op.reset_mock()
            mock_plot_strategy.plot.reset_mock()

            custom_ax: Any = mock.MagicMock()
            kwargs: dict[str, Any] = {"param1": "value1", "param2": "value2"}
            result = self.frame.plot("custom_plot", ax=custom_ax, **kwargs)

            mock_create_op.assert_called_once_with("custom_plot")
            # Verify that custom parameters are passed through
            call_kwargs = mock_plot_strategy.plot.call_args[1]
            assert call_kwargs["ax"] is custom_ax
            assert call_kwargs["param1"] == "value1"
            assert call_kwargs["param2"] == "value2"
            assert result is mock_ax

    def test_plot_with_optional_parameters(self) -> None:
        """Test plot method with optional parameters for conditional branches"""
        with mock.patch("wandas.visualization.plotting.create_operation") as mock_create_op:
            mock_plot_strategy: Any = mock.MagicMock()
            mock_create_op.return_value = mock_plot_strategy
            mock_ax: Any = mock.MagicMock()
            mock_plot_strategy.plot.return_value = mock_ax

            # Test with all optional parameters
            self.frame.plot(
                xlabel="Custom X",
                ylabel="Custom Y",
                alpha=0.5,
                xlim=(0, 1000),
                ylim=(-60, 0),
            )

            call_kwargs = mock_plot_strategy.plot.call_args[1]
            assert call_kwargs["xlabel"] == "Custom X"
            assert call_kwargs["ylabel"] == "Custom Y"
            assert call_kwargs["alpha"] == 0.5
            assert call_kwargs["xlim"] == (0, 1000)
            assert call_kwargs["ylim"] == (-60, 0)

    def test_plot_matrix(self) -> None:
        """Test plot_matrix method"""
        with mock.patch("wandas.visualization.plotting.create_operation") as mock_create_op:
            mock_plot_strategy: Any = mock.MagicMock()
            mock_create_op.return_value = mock_plot_strategy
            mock_ax: Any = mock.MagicMock()
            mock_plot_strategy.plot.return_value = mock_ax

            # テスト実行（デフォルトパラメータ）
            result: Any = self.frame.plot_matrix()

            # プロットストラテジーの作成を検証
            mock_create_op.assert_called_once_with("matrix")

            # プロットメソッドの呼び出しを検証
            mock_plot_strategy.plot.assert_called_once_with(self.frame)

            # 戻り値を検証
            assert result is mock_ax

            # モックをリセット
            mock_create_op.reset_mock()
            mock_plot_strategy.plot.reset_mock()

            # カスタムパラメータでテスト
            kwargs: dict[str, Any] = {
                "vmin": -10,
                "vmax": 10,
                "cmap": "viridis",
                "title": "Test Matrix Plot",
            }
            result = self.frame.plot_matrix(plot_type="custom_matrix", **kwargs)

            # カスタムプロットタイプでの呼び出しを検証
            mock_create_op.assert_called_once_with("custom_matrix")

            # カスタムパラメータの渡し方を検証
            mock_plot_strategy.plot.assert_called_once_with(self.frame, **kwargs)

            # 戻り値を検証
            assert result is mock_ax

    def test_ifft(self) -> None:
        """Test ifft method"""
        with (
            mock.patch("wandas.frames.channel.ChannelFrame") as mock_channel_frame,
            mock.patch("wandas.processing.create_operation") as mock_create_op,
        ):
            mock_ifft_op: Any = mock.MagicMock()
            mock_create_op.return_value = mock_ifft_op
            mock_time_series: DaArray = mock.MagicMock(spec=DaArray)
            mock_ifft_op.process.return_value = mock_time_series
            mock_result: Any = mock.MagicMock()
            mock_channel_frame.return_value = mock_result
            self.frame = self.frame.with_source_time_offset(6.25)

            result = self.frame.ifft()

            mock_create_op.assert_called_once_with(
                "ifft", _SAMPLING_RATE, n_fft=_N_FFT, window=_WINDOW, win_length=_N_FFT
            )
            mock_ifft_op.process.assert_called_once_with(self.data)

            mock_channel_frame.assert_called_once_with(
                data=mock_time_series,
                sampling_rate=_SAMPLING_RATE,
                label=f"ifft({self.frame.label})",
                metadata=self.frame.metadata,
                channel_metadata=self.frame._borrowed_channel_metadata_descriptors(),
                channel_ids=self.frame._channel_ids,
                source_time_offset=mock.ANY,
                lineage=mock.ANY,
                previous=self.frame,
            )
            np.testing.assert_array_equal(
                mock_channel_frame.call_args.kwargs["source_time_offset"],
                np.array([6.25, 6.25]),
            )

            assert result is mock_result

    def test_mismatch_sampling_rate_error(self) -> None:
        """Test that operations with mismatched sampling rates raise ValueError"""
        other_data: DaArray = _da_from_array(create_complex_data(_SHAPE), chunks=(1, -1))
        other_frame: SpectralFrame = SpectralFrame(
            data=other_data,
            sampling_rate=22050,  # Different sampling rate
            n_fft=_N_FFT,
            window=_WINDOW,
        )

        with pytest.raises(ValueError, match=r"Sampling rate mismatch"):
            _ = self.frame + other_frame

    def test_noct_synthesis_sampling_rate_error(self) -> None:
        """
        Test that noct_synthesis raises ValueError when sampling rate is not 48000Hz
        """
        # SpectralFrameのsampling_rateは44100Hzで設定されているので、
        # noct_synthesisを呼び出すとValueErrorが発生するはず
        with pytest.raises(
            ValueError,
            match="noct_synthesis can only be used with a sampling rate of 48000 Hz.",
        ):
            self.frame.noct_synthesis(fmin=125.0, fmax=8000.0, n=3)

    @pytest.mark.parametrize(
        ("G", "error_type"),  # noqa: N803
        [
            pytest.param(False, TypeError, id="bool"),
            pytest.param(10.0, TypeError, id="float"),
            pytest.param(3, ValueError, id="unsupported"),
        ],
    )
    def test_noct_synthesis_public_method_rejects_invalid_g_before_backend(
        self,
        G: Any,  # noqa: N803
        error_type: type[Exception],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Public synthesis validates G before optional dependency execution."""
        frame = SpectralFrame(
            data=self.data,
            sampling_rate=48000,
            n_fft=_N_FFT,
            window=_WINDOW,
        )

        def fail_backend(*_args: Any, **_kwargs: Any) -> None:
            raise AssertionError("invalid G reached an optional backend")

        monkeypatch.setattr("wandas.processing.spectral.require_mosqito_center_freq", fail_backend)
        monkeypatch.setattr("wandas.processing.spectral.noct_synthesis", fail_backend)

        with pytest.raises(error_type, match="Specify G=2 or G=10"):
            frame.noct_synthesis(fmin=125.0, fmax=8000.0, G=G)

    def test_noct_synthesis(self) -> None:
        """Test noct_synthesis method"""
        # 正しいサンプリングレートでSpectralFrameを作成
        correct_sr_frame = SpectralFrame(
            data=self.data,
            sampling_rate=48000,  # 正しいサンプリングレート
            n_fft=_N_FFT,
            window=_WINDOW,
            label="test_frame",
            metadata={"test": "metadata"},
            channel_metadata=self.channel_metadata,
            source_time_offset=6.25,
        )

        with (
            mock.patch("wandas.frames.noct.NOctFrame") as mock_noct_frame,
            mock.patch("wandas.processing.create_operation") as mock_create_op,
        ):
            # NOctSynthesisオペレーションのモック設定
            mock_noct_op: Any = mock.MagicMock()
            mock_create_op.return_value = mock_noct_op
            mock_spectrum_data: DaArray = mock.MagicMock(spec=DaArray)
            mock_noct_op.process.return_value = mock_spectrum_data

            # NOctFrameのモック設定
            mock_result: Any = mock.MagicMock()
            mock_noct_frame.return_value = mock_result

            # テスト実行
            fmin: float = 125.0
            fmax: float = 8000.0
            n: int = 3
            G: int = 10  # noqa: N806
            fr: int = 1000

            result = correct_sr_frame.noct_synthesis(fmin=fmin, fmax=fmax, n=n, G=G, fr=fr)

            # オペレーション作成の検証
            mock_create_op.assert_called_once_with(
                "noct_synthesis",
                48000,
                fmin=fmin,
                fmax=fmax,
                n=n,
                G=G,
                fr=fr,
                n_fft=correct_sr_frame.n_fft,
                window=correct_sr_frame.window,
                win_length=correct_sr_frame.win_length,
            )

            # プロセスの呼び出し検証
            mock_noct_op.process.assert_called_once_with(correct_sr_frame._data)

            # NOctFrameの作成検証
            mock_noct_frame.assert_called_once_with(
                data=mock_spectrum_data,
                sampling_rate=48000,
                fmin=fmin,
                fmax=fmax,
                n=n,
                G=G,
                fr=fr,
                label=f"1/{n}Oct of {correct_sr_frame.label}",
                metadata=correct_sr_frame.metadata,
                channel_metadata=correct_sr_frame._borrowed_channel_metadata_descriptors(),
                channel_ids=correct_sr_frame._channel_ids,
                source_time_offset=mock.ANY,
                lineage=mock.ANY,
                previous=correct_sr_frame,
            )
            np.testing.assert_array_equal(
                mock_noct_frame.call_args.kwargs["source_time_offset"],
                np.array([6.25, 6.25]),
            )

            # 結果の検証
            assert result is mock_result

    def test_noct_synthesis_materializes_default_params_without_metadata_duplication(self) -> None:
        """Real noct_synthesis preserves metadata and stores params in lineage."""
        user_metadata: dict[str, Any] = {
            "test": "metadata",
            "recording": {"take": "A"},
        }
        frame = SpectralFrame(
            data=_da_from_array(create_complex_data(_SHAPE), chunks=(1, -1)),
            sampling_rate=48000,
            n_fft=_N_FFT,
            window=_WINDOW,
            label="test_frame",
            metadata=user_metadata,
            channel_metadata=self.channel_metadata,
        )

        result = frame.noct_synthesis(fmin=125.0, fmax=8000.0)

        assert result.metadata == user_metadata
        assert result.fmin == 125.0
        assert result.fmax == 8000.0
        assert result.n == 3
        assert result.G == 10
        assert result.fr == 1000

        expected_params = {"fmin": 125.0, "fmax": 8000.0}
        assert result.operation_history[-1] == {
            "operation": "wandas.spectral.noct_synthesis",
            "version": 3,
            "params": expected_params,
        }
        for param_name in expected_params:
            assert param_name not in result.metadata

    def test_to_dataframe(self) -> None:
        """Test to_dataframe converts frame data to DataFrame with frequency index."""
        # SpectralFrameの作成
        spectral_frame = SpectralFrame(
            data=self.data,
            sampling_rate=_SAMPLING_RATE,
            n_fft=_N_FFT,
            window=_WINDOW,
            channel_metadata=self.channel_metadata,
        )

        # DataFrame変換
        df = spectral_frame.to_dataframe()

        # DataFrameの検証
        assert isinstance(df, pd.DataFrame)
        assert df.shape == (_SHAPE[1], _SHAPE[0])  # (freq_bins, channels)
        assert df.index.name == "frequency"
        assert list(df.columns) == ["ch1", "ch2"]

        # 周波数インデックスの検証
        expected_freqs = spectral_frame.freqs
        np.testing.assert_array_almost_equal(df.index.values, expected_freqs)

    def test_to_dataframe_single_channel(self) -> None:
        """Test to_dataframe with single channel."""
        # 単一チャネルのデータ作成
        single_channel_data = self.data[0:1, :]  # 最初のチャネルのみ
        single_channel_metadata = [self.channel_metadata[0]]

        spectral_frame = SpectralFrame(
            data=single_channel_data,
            sampling_rate=_SAMPLING_RATE,
            n_fft=_N_FFT,
            window=_WINDOW,
            channel_metadata=single_channel_metadata,
        )

        df = spectral_frame.to_dataframe()

        assert isinstance(df, pd.DataFrame)
        assert df.shape == (_SHAPE[1], 1)  # (freq_bins, 1)
        assert df.index.name == "frequency"
        assert list(df.columns) == ["ch1"]

    def test_spectral_info_includes_frequency_resolution(self, capsys: pytest.CaptureFixture[str]) -> None:
        """Test that info() includes frequency resolution (ΔF)."""
        self.frame.info()
        output = capsys.readouterr().out

        # デルタFが含まれていることを確認
        assert "Frequency resolution (ΔF):" in output

        # 理論値との比較
        assert self.frame.n_fft is not None
        expected_delta_f = self.frame.sampling_rate / self.frame.n_fft
        assert f"{expected_delta_f:.1f} Hz" in output

    def test_spectral_info_display(self, capsys: pytest.CaptureFixture[str]) -> None:
        """Test that info() displays spectral frame information without errors."""
        self.frame.info()
        output = capsys.readouterr().out

        # 基本的な情報が出力されていることを確認
        assert "SpectralFrame Information:" in output
        assert "Channels:" in output
        assert "Sampling rate:" in output
        assert "FFT size:" in output
        assert "Frequency range:" in output
        assert "Frequency bins:" in output
        assert "Channel labels:" in output

    def test_spectral_info_values_are_correct(self, capsys: pytest.CaptureFixture[str]) -> None:
        """Test that info() displays correct values."""
        self.frame.info()
        output = capsys.readouterr().out

        # 理論値の計算
        assert self.frame.n_fft is not None
        delta_f = self.frame.sampling_rate / self.frame.n_fft

        # 出力に理論値が含まれることを確認
        assert f"Channels: {self.frame.n_channels}" in output
        assert f"Sampling rate: {self.frame.sampling_rate} Hz" in output
        assert f"FFT size: {self.frame.n_fft}" in output
        assert f"Frequency resolution (ΔF): {delta_f:.1f} Hz" in output
        assert f"Frequency bins: {len(self.frame.freqs)}" in output

    def test_spectral_info_with_operation_history(self, capsys: pytest.CaptureFixture[str]) -> None:
        """Test info() with operation history."""
        # 操作履歴を持つフレームを作成
        frame_with_ops = SpectralFrame(
            data=self.data,
            sampling_rate=_SAMPLING_RATE,
            n_fft=_N_FFT,
            window=_WINDOW,
            lineage=source_lineage(
                [
                    {"operation": "first", "version": 1, "params": {}},
                    {"operation": "second", "version": 1, "params": {}},
                ]
            ),
            channel_metadata=self.channel_metadata,
        )

        frame_with_ops.info()
        output = capsys.readouterr().out

        # 操作履歴が表示されていることを確認
        assert "Operations Applied: 2" in output

    def test_get_additional_init_kwargs(self) -> None:
        """Test _get_additional_init_kwargs returns correct parameters"""
        kwargs = self.frame._get_additional_init_kwargs()

        assert "n_fft" in kwargs
        assert "window" in kwargs
        assert kwargs["n_fft"] == _N_FFT
        assert kwargs["window"] == _WINDOW


class TestSpectralFrameCoverage:
    """Additional tests for SpectralFrame coverage."""

    def setup_method(self) -> None:
        rng = np.random.default_rng(99)  # deterministic seed for reproducibility
        self.complex_data = rng.random(_SHAPE) + 1j * rng.random(_SHAPE)
        self.data = _da_from_array(self.complex_data, chunks=(1, -1))
        self.frame = SpectralFrame(
            data=self.data,
            sampling_rate=_SAMPLING_RATE,
            n_fft=_N_FFT,
        )

    def test_binary_op_from_empty_history_adds_one_record(self) -> None:
        """A binary operation adds one history entry to an empty history."""
        # Start with an empty history.
        assert self.frame.operation_history == []

        other = self.frame * 2

        # Should produce valid metadata and a single history entry
        assert other.metadata is not None
        assert other.operation_history is not None
        assert len(other.operation_history) == 1


class TestSpectralFrameNumericalVerification:
    """Pillar 3 & 4: Numerical verification using known signals (non-mocked)."""

    @pytest.mark.parametrize("window_name", ["boxcar", "hann"])
    def test_fft_ifft_reconstructs_documented_windowed_input(
        self,
        channel_frame: ChannelFrame,
        window_name: str,
    ) -> None:
        """The public round trip returns the prepared input times its window."""
        from scipy.signal import get_window

        n_fft = 2048
        spectral = channel_frame.fft(n_fft=n_fft, window=window_name)
        recovered = spectral.ifft()

        expected = channel_frame.data[..., :n_fft] * get_window(window_name, n_fft)
        np.testing.assert_allclose(recovered.data, expected, rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize("window_name", ["boxcar", "hann"])
    def test_zero_padded_fft_ifft_returns_windowed_samples_then_zeros(self, window_name: str) -> None:
        """A short input round-trips with the window over its own samples."""
        from scipy.signal import get_window

        values = np.random.default_rng(5).standard_normal((2, 100))
        frame = ChannelFrame.from_numpy(values, sampling_rate=_SAMPLING_RATE)

        spectral = frame.fft(n_fft=256, window=window_name)
        recovered = spectral.ifft()

        assert spectral.win_length == 100
        expected = np.pad(values * get_window(window_name, 100), ((0, 0), (0, 156)))
        np.testing.assert_allclose(recovered.data, expected, rtol=1e-12, atol=1e-12)

    def test_spectral_data_is_complex(self, channel_frame: ChannelFrame) -> None:
        """SpectralFrame data must be complex-typed.

        Pillar 3: Data types are correct (complex for spectral).
        """
        spectral = channel_frame.fft()
        assert np.iscomplexobj(spectral.data), "SpectralFrame data must be complex-typed"

    def test_ifft_returns_real_data(self, channel_frame: ChannelFrame) -> None:
        """IFFT result must be real-typed.

        Pillar 3: Data types are correct (real for time).
        """
        spectral = channel_frame.fft()
        recovered = spectral.ifft()
        assert np.isrealobj(recovered.data), "IFFT result must be real-typed"

    def test_fft_shape_matches_theoretical_bins(self, channel_frame: ChannelFrame) -> None:
        """FFT output frequency bins = n_fft // 2 + 1.

        Pillar 3: Output shapes match theoretical values.
        Uses 2-channel channel_frame to test multi-channel shape.
        """
        n_fft = 2048
        spectral = channel_frame.fft(n_fft=n_fft)
        expected_freq_bins = n_fft // 2 + 1  # Theoretical: real FFT produces N/2+1 bins
        # 2-channel frame: shape is (n_channels, n_freq_bins)
        assert spectral.shape == (2, expected_freq_bins), (
            f"Expected (2, {expected_freq_bins}) for n_fft={n_fft}, got {spectral.shape}"
        )

    def test_fft_peak_at_known_frequency(self, mono_frame: ChannelFrame) -> None:
        """FFT of 440 Hz sine peaks at 440 Hz bin.

        Pillar 4: Known-signal theoretical value verification.
        Tolerance: ±1 FFT bin — spectral leakage at bin boundaries.
        """
        spectral = mono_frame.fft(n_fft=2048)
        magnitude = spectral.magnitude
        # mono_frame produces 1D spectral shape (n_freq_bins,)
        peak_idx = np.argmax(magnitude)
        freqs = spectral.freqs
        detected_freq = freqs[peak_idx]

        # ±1 bin tolerance for spectral leakage at bin boundaries
        bin_resolution = freqs[1] - freqs[0]
        assert abs(detected_freq - 440.0) <= bin_resolution, f"Expected peak near 440 Hz, got {detected_freq:.1f} Hz"

    def test_fft_cross_rate_operations_raise_error(self) -> None:
        """Operations between SpectralFrames with different sampling rates raise ValueError.

        Pillar 3: Sampling rate constraint enforcement.
        """
        from wandas.frames.spectral import SpectralFrame

        n_fft = 1024
        shape = (1, n_fft // 2 + 1)
        data1 = da.from_array(np.ones(shape, dtype=complex), chunks=(1, -1))
        data2 = da.from_array(np.ones(shape, dtype=complex), chunks=(1, -1))

        frame1 = SpectralFrame(data=data1, sampling_rate=44100, n_fft=n_fft)
        frame2 = SpectralFrame(data=data2, sampling_rate=22050, n_fft=n_fft)

        with pytest.raises(ValueError, match=r"Sampling rate mismatch"):
            _ = frame1 + frame2


@pytest.mark.parametrize(("method", "frame_name"), [("fft", "SpectralFrame"), ("cepstrum", "CepstralFrame")])
def test_empty_input_with_explicit_n_fft_records_no_analysis_window(method: str, frame_name: str) -> None:
    source = ChannelFrame.from_numpy(np.empty((1, 0)), 48000)

    with pytest.raises(ValueError, match=rf"Invalid win_length for {frame_name}\n  Got: 0"):
        getattr(source, method)(n_fft=8)


class TestSpectralFrameFindPeaks:
    """find_peaks: table contract, channel reference, and the scipy peak picker it wraps."""

    def setup_method(self) -> None:
        fs, n = 8000, 16000
        t = np.arange(n) / fs
        # Tones on exact Welch bins (fs / n_fft = 1.953125 Hz) with a little noise.
        rng = np.random.default_rng(0)
        data: NDArrayReal = np.vstack(
            [
                2.0 * np.sin(2 * np.pi * 500.0 * t) + 0.5 * np.sin(2 * np.pi * 1500.0 * t),
                1.0 * np.sin(2 * np.pi * 1000.0 * t),
            ]
        ) + 1e-4 * rng.standard_normal((2, n))
        self.cf = ChannelFrame.from_numpy(data, sampling_rate=fs, ch_labels=["a", "b"], ch_units="Pa")
        self.spectrum = self.cf.welch(n_fft=4096)

    def test_returns_table_without_touching_the_frame(self) -> None:
        history_before = list(self.spectrum.operation_history)
        data_before = np.array(self.spectrum.data)

        peaks = self.spectrum.find_peaks()

        assert isinstance(peaks, pd.DataFrame)
        assert list(peaks.columns) == ["channel", "frequency", "level_db", "amplitude", "prominence_db"]
        assert self.spectrum.operation_history == history_before
        np.testing.assert_array_equal(np.array(self.spectrum.data), data_before)

    def test_finds_tones_with_welch_amplitude_and_channel_reference(self) -> None:
        peaks = self.spectrum.find_peaks(min_prominence_db=20.0)

        assert list(peaks["channel"]) == ["a", "a", "b"]
        np.testing.assert_allclose(peaks["frequency"], [500.0, 1500.0, 1000.0])
        # welch() gives the peak amplitude of a tone; the noise floor shifts it slightly.
        np.testing.assert_allclose(peaks["amplitude"], [2.0, 0.5, 1.0], rtol=1e-3)
        np.testing.assert_allclose(peaks["level_db"], 20 * np.log10(peaks["amplitude"] / 2e-5), rtol=1e-12)

    def test_rows_match_scipy_find_peaks_on_db(self) -> None:
        from scipy.signal import find_peaks

        peaks = self.spectrum.find_peaks(min_prominence_db=3.0)

        for label, level in zip(["a", "b"], self.spectrum.dB):
            indices, properties = find_peaks(level, prominence=3.0)
            rows = peaks[peaks["channel"] == label]
            np.testing.assert_array_equal(rows["frequency"], self.spectrum.freqs[indices])
            np.testing.assert_array_equal(rows["prominence_db"], properties["prominences"])

    def test_options_are_forwarded_per_channel(self) -> None:
        peaks = self.spectrum.find_peaks(min_prominence_db=20.0, fmin=800.0, max_peaks=1)
        np.testing.assert_allclose(peaks["frequency"], [1500.0, 1000.0])

    def test_parabolic_interpolation_moves_an_off_bin_tone_towards_its_frequency(self) -> None:
        fs, true_freq = 8000, 1003.0  # bin width 7.8125 Hz: 1003 Hz lies between bins
        t = np.arange(fs * 2) / fs
        spectrum = ChannelFrame.from_numpy(np.sin(2 * np.pi * true_freq * t)[None, :], sampling_rate=fs).welch(
            n_fft=1024
        )

        on_bin = spectrum.find_peaks(min_prominence_db=20.0, max_peaks=1)["frequency"].iloc[0]
        refined = spectrum.find_peaks(min_prominence_db=20.0, max_peaks=1, interpolation="parabolic")
        refined_freq = refined["frequency"].iloc[0]

        assert abs(refined_freq - true_freq) < abs(on_bin - true_freq)
        assert abs(refined_freq - true_freq) < 0.5

    @pytest.mark.parametrize(
        "floor_options",
        [{"floor": "median"}, {"floor": "local_mean", "floor_half_width_hz": 750.0}],
    )
    def test_floor_drops_noise_peaks_of_one_window(self, floor_options: dict[str, object]) -> None:
        # One unaveraged FFT window of tones in noise: prominence alone also keeps noise bins.
        fs, n = 48000, 2048
        t = np.arange(n) / fs
        rng = np.random.default_rng(1)
        data = 0.5 * np.sin(2 * np.pi * 440 * t) + 0.2 * np.sin(2 * np.pi * 1320 * t) + 0.01 * rng.standard_normal(n)
        spectrum = ChannelFrame.from_numpy(data[None, :], sampling_rate=fs).fft(n_fft=n, window="hann")

        prominence_only = spectrum.find_peaks(min_prominence_db=15.0)
        over_floor = spectrum.find_peaks(min_prominence_db=15.0, min_over_floor_db=20.0, **floor_options)  # ty: ignore[invalid-argument-type]

        assert len(prominence_only) > 2
        np.testing.assert_allclose(over_floor["frequency"], [440.0, 1320.0], atol=fs / n)

    def test_zero_channel_frame_gives_empty_table_with_columns(self) -> None:
        empty = SpectralFrame(da.zeros((0, 513), dtype=complex, chunks=-1), sampling_rate=8000, n_fft=1024)
        peaks = empty.find_peaks()
        assert peaks.empty
        assert list(peaks.columns) == ["channel", "frequency", "level_db", "amplitude", "prominence_db"]

    def test_no_peaks_gives_empty_table_with_columns(self) -> None:
        peaks = self.spectrum.find_peaks(min_prominence_db=1e6)
        assert peaks.empty
        assert list(peaks.columns) == ["channel", "frequency", "level_db", "amplitude", "prominence_db"]

    def test_unknown_interpolation_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown peak interpolation"):
            self.spectrum.find_peaks(interpolation="cubic")  # ty: ignore[invalid-argument-type]
