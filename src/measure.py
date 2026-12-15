"""Resource measurement helpers: time, peak memory, model size, estimated energy.

Unit note: 1 MB here means 1,048,576 bytes (MiB) for both memory and model size.
Peak memory is sampled and therefore noisy; energy is an ESTIMATE, never a
direct measurement (NFR-9).
"""
import os
import pickle
import threading
import time

import psutil

MB = 1024 * 1024


class Timer:
    """Context manager: wall-clock time of a block using time.perf_counter().

    Usage:
        with Timer() as t:
            model.fit(X, y)
        t.elapsed_s
    """

    def __init__(self):
        self.elapsed_s = None
        self._start = None

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.elapsed_s = time.perf_counter() - self._start
        return False


class PeakMemory:
    """Context manager: peak increase of process memory (RSS) during a block.

    A background thread samples the RSS of the current process every
    `interval_s` seconds. `peak_mem_mb` = highest sample minus the RSS at the
    start of the block (never below 0). Only this process is measured, which is
    correct for single-core (n_jobs=1) runs. Sampling can miss very short
    spikes, so treat the value as an estimate with noise.
    """

    def __init__(self, interval_s=0.005):
        self.interval_s = interval_s
        self.baseline_mb = None
        self.peak_rss_mb = None
        self.peak_mem_mb = None
        self._proc = psutil.Process(os.getpid())
        self._stop = threading.Event()
        self._thread = None

    def _rss_mb(self):
        return self._proc.memory_info().rss / MB

    def _run(self):
        while not self._stop.is_set():
            rss = self._rss_mb()
            if rss > self.peak_rss_mb:
                self.peak_rss_mb = rss
            self._stop.wait(self.interval_s)

    def __enter__(self):
        self.baseline_mb = self._rss_mb()
        self.peak_rss_mb = self.baseline_mb
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        final = self._rss_mb()
        self._stop.set()
        self._thread.join()
        self.peak_rss_mb = max(self.peak_rss_mb, final)
        self.peak_mem_mb = max(0.0, self.peak_rss_mb - self.baseline_mb)
        return False


def model_size_mb(model):
    """Size of the pickled trained model in MB (1 MB = 1,048,576 bytes)."""
    return len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL)) / MB


class EnergyTracker:
    """Optional context manager: ESTIMATED energy (kWh) and CO2e (kg) via CodeCarbon.

    Never raises if CodeCarbon fails. Check `available`; when False the values
    stay None and `error` holds the reason. Results are an estimate only and
    must be labelled as such in every table and in the paper.
    """

    label = "estimated"

    def __init__(self, project_name="green-ai-fraud", measure_power_secs=1):
        self.project_name = project_name
        self.measure_power_secs = measure_power_secs
        self.energy_kwh = None
        self.co2e_kg = None
        self.available = False
        self.error = None
        self._tracker = None

    def __enter__(self):
        try:
            from codecarbon import EmissionsTracker
            self._tracker = EmissionsTracker(
                project_name=self.project_name,
                measure_power_secs=self.measure_power_secs,
                save_to_file=False,
                log_level="error",
            )
            self._tracker.start()
            self.available = True
        except Exception as e:  # CodeCarbon is optional; never break the experiment
            self.available = False
            self.error = f"start failed: {e}"
            self._tracker = None
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._tracker is not None:
            try:
                emissions = self._tracker.stop()
                data = getattr(self._tracker, "final_emissions_data", None)
                energy = getattr(data, "energy_consumed", None)
                self.energy_kwh = float(energy) if energy is not None else None
                self.co2e_kg = float(emissions) if emissions is not None else None
                if not self.energy_kwh and not self.co2e_kg:
                    self.error = "CodeCarbon returned zero or no values (block too short?)"
            except Exception as e:
                self.available = False
                self.error = f"stop failed: {e}"
        return False
