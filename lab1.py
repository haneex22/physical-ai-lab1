from pathlib import Path
import csv

import numpy as np
import mujoco

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Параметры модели и эксперимента
ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MODEL_FILE = ROOT / "arm2.xml"
RESULTS.mkdir(exist_ok=True)

DT = 0.002
TARGET = np.array([0.4, -0.5])
KP, KD = 500.0, 50.0
LIMIT = 50.0
DURATION = 5.0
SEED = 42


# Создание модели и состояния симуляции
def new_sim(physics_dt=None):
    model = mujoco.MjModel.from_xml_path(str(MODEL_FILE))

    if physics_dt is not None:
        model.opt.timestep = physics_dt

    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    return model, data


# PD-регулятор с ограничением управляющего воздействия
def controller(q, dq, bias):
    return np.clip(
        KP * (TARGET - q) - KD * dq + bias,
        -LIMIT,
        LIMIT,
    )


# Основной цикл моделирования, управления и диагностики
def run_loop(
    control_hz=500,
    delay_ms=0,
    sigma=0.0,
    fault=False,
    detector=False,
    duration=DURATION,
    seed=SEED,
    physics_dt=None,
    actuator_fault=False,
    actuator_fault_time=2.0,
):
    model, data = new_sim(physics_dt)
    observer_model, observer = new_sim(model.opt.timestep)

    dt = model.opt.timestep
    rng = np.random.default_rng(seed)
    delay_steps = int(round(delay_ms / 1000 / dt))

    sample_history = []
    variance_window = []
    window = 25
    variance_threshold = 0.05
    fault_time = 2.0
    fault_sigma = 0.5

    detected = False
    detection_time = None
    next_control_time = 0.0
    period = 1.0 / control_hz

    tlog, qlog, mlog, elog, ulog, dlog, vlog = (
        [], [], [], [], [], [], []
    )

    for step in range(int(round(duration / dt))):
        t = data.time
        qtrue, dqtrue = data.qpos[:2].copy(), data.qvel[:2].copy()

        # Формирование измерений с заданным уровнем шума
        current_sigma = fault_sigma if (fault and t >= fault_time) else sigma
        qmeas = qtrue + rng.normal(0, current_sigma, 2)
        dqmeas = dqtrue + rng.normal(0, current_sigma, 2)
        sample_history.append((qmeas.copy(), dqmeas.copy()))

        # Анализ остатка для обнаружения неисправности
        residual = float(qmeas[1] - observer.qpos[1])
        variance_window.append(residual)

        if len(variance_window) > window:
            variance_window.pop(0)

        var = (
            float(np.var(variance_window))
            if len(variance_window) == window
            else 0.0
        )

        if (
            detector
            and fault
            and t >= fault_time
            and len(variance_window) == window
            and var > variance_threshold
        ):
            if not detected:
                detected = True
                detection_time = t

        # Использование измерений с заданной задержкой
        hist_idx = max(0, len(sample_history) - 1 - delay_steps)
        q_del, dq_del = sample_history[hist_idx]

        # При отказе второго датчика используется наблюдатель
        if detected:
            q_est = np.array([q_del[0], observer.qpos[1]])
            dq_est = np.array([dq_del[0], observer.qvel[1]])
        else:
            q_est, dq_est = q_del.copy(), dq_del.copy()

        # При отказе второго привода команда на него не подаётся.
        actuator_failed = actuator_fault and t >= actuator_fault_time

        # Обновление управляющего воздействия
        if t + 1e-12 >= next_control_time:
            bias = (
                observer.qfrc_bias[:2].copy()
                if detected
                else data.qfrc_bias[:2].copy()
            )

            command = controller(q_est, dq_est, bias)
            if actuator_failed:
                command[1] = 0.0
                # В деградированном режиме сохраняется управление первым суставом.
                command[0] = np.clip(
                    KP * (TARGET[0] - q_est[0]) - KD * dq_est[0] + bias[0],
                    -LIMIT, LIMIT,
                )
            data.ctrl[:2] = command
            next_control_time += period

        if actuator_failed:
            data.ctrl[1] = 0.0

        # Синхронное обновление наблюдателя и основной модели
        observer.ctrl[:] = data.ctrl[:]
        mujoco.mj_step(observer_model, observer)
        mujoco.mj_step(model, data)

        # Сохранение результатов текущего шага
        tlog.append(data.time)
        qlog.append(data.qpos[:2].copy())
        mlog.append(qmeas.copy())
        elog.append(q_est.copy())
        ulog.append(data.ctrl[:2].copy())
        dlog.append(detected)
        vlog.append(var)

    qlog, mlog, elog, ulog = map(
        np.asarray,
        (qlog, mlog, elog, ulog),
    )

    # Расчёт показателей качества управления
    err = qlog - TARGET

    metrics = {
        "RMSE_Joint1": float(np.sqrt(np.mean(err[:, 0] ** 2))),
        "RMSE_Joint2": float(np.sqrt(np.mean(err[:, 1] ** 2))),
        "Final_Error_Joint1": float(abs(err[-1, 0])),
        "Final_Error_Joint2": float(abs(err[-1, 1])),
        "Final_Velocity_Joint1": float(abs(data.qvel[0])),
        "Final_Velocity_Joint2": float(abs(data.qvel[1])),
        "Stable": bool(
            abs(err[-1, 0]) <= 0.1
            and abs(err[-1, 1]) <= 0.1
            and abs(data.qvel[0]) <= 0.2
            and abs(data.qvel[1]) <= 0.2
        ),
        "Actuator_Fault": bool(actuator_fault),
        "Actuator_Fault_Time_s": actuator_fault_time if actuator_fault else "",
        "Detector_Triggered": bool(detected),
        "Detection_Time_s": detection_time if detection_time is not None else "",
    }

    return {
        "time": np.asarray(tlog),
        "q": qlog,
        "measured": mlog,
        "estimated": elog,
        "control": ulog,
        "detected": np.asarray(dlog),
        "variance": np.asarray(vlog),
        "metrics": metrics,
    }


# Построение и сохранение графиков
def save_plot(x, ys, labels, title, xlabel, ylabel, filename, vertical=None):
    fig, ax = plt.subplots(figsize=(9, 5))

    for y, label in zip(ys, labels):
        ax.plot(x, y, label=label)

    if vertical is not None:
        ax.axvline(vertical, linestyle="--", label="Fault / test boundary")

    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / filename, dpi=160)
    plt.close(fig)


# Сохранение результатов в CSV
def write_csv(filename, rows):
    if not rows:
        return

    with (RESULTS / filename).open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0]),
            delimiter=";",
        )
        writer.writeheader()
        writer.writerows(rows)


# Эксперимент 1: свободная динамика манипулятора
def experiment_baseline():
    model, data = new_sim()
    t, q = [], []

    for _ in range(int(round(DURATION / model.opt.timestep))):
        t.append(data.time)
        q.append(data.qpos[:2].copy())
        mujoco.mj_step(model, data)

    q = np.asarray(q)

    save_plot(
        t,
        [q[:, 0], q[:, 1]],
        ["Joint 1", "Joint 2"],
        "Free dynamics baseline",
        "Time (s)",
        "Angle (rad)",
        "baseline.png",
    )


# Эксперимент 2: работа PD-регулятора
def experiment_control():
    r = run_loop()

    save_plot(
        r["time"],
        [r["q"][:, 0], r["q"][:, 1]],
        ["Joint 1", "Joint 2"],
        "PD control",
        "Time (s)",
        "Angle (rad)",
        "control.png",
    )

    write_csv("control.csv", [r["metrics"]])


# Эксперимент 3: влияние частоты управления
def experiment_frequency():
    rates = [1000, 500, 200, 100, 50, 20]
    rows = []

    for hz in rates:
        r = run_loop(control_hz=hz, physics_dt=0.001)
        rows.append({"Requested_Hz": hz, "Actual_Hz": hz, **r["metrics"]})

    write_csv("frequency.csv", rows)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(
        [row["Requested_Hz"] for row in rows],
        [row["RMSE_Joint1"] for row in rows],
        marker="o",
        label="Joint 1",
    )
    ax.plot(
        [row["Requested_Hz"] for row in rows],
        [row["RMSE_Joint2"] for row in rows],
        marker="o",
        label="Joint 2",
    )

    ax.set_xscale("log")
    ax.set_xlabel("Control frequency (Hz)")
    ax.set_ylabel("RMSE (rad)")
    ax.set_title("Frequency experiment")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "frequency.png", dpi=160)
    plt.close(fig)


# Эксперимент 4: влияние задержки измерений
def experiment_delay():
    delays = [0, 5, 10, 20, 50, 100, 200]
    rows = []

    for ms in delays:
        r = run_loop(control_hz=500, delay_ms=ms)
        rows.append({"Delay_ms": ms, **r["metrics"]})

    write_csv("delay.csv", rows)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(
        [row["Delay_ms"] for row in rows],
        [row["RMSE_Joint1"] for row in rows],
        marker="o",
        label="Joint 1",
    )
    ax.plot(
        [row["Delay_ms"] for row in rows],
        [row["RMSE_Joint2"] for row in rows],
        marker="o",
        label="Joint 2",
    )

    ax.set_xlabel("Delay (ms)")
    ax.set_ylabel("RMSE (rad)")
    ax.set_title("Delay experiment")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "delay.png", dpi=160)
    plt.close(fig)


# Эксперимент 5: отказ датчика и резервное управление
def experiment_fail_operational():
    no_det = run_loop(sigma=0.1, fault=True, detector=False)
    det = run_loop(sigma=0.1, fault=True, detector=True)

    rows = []

    for name, r in [("Without detector", no_det), ("With detector", det)]:
        rows.append({"Mode": name, **r["metrics"]})

    write_csv("fail_operational.csv", rows)

    # Сравнение положения второго сустава в двух режимах
    save_plot(
        det["time"],
        [no_det["q"][:, 1], det["q"][:, 1]],
        ["Without detector", "With detector"],
        "Fail-Operational comparison: Joint 2",
        "Time (s)",
        "Angle (rad)",
        "fail_operational.png",
        vertical=2.0,
    )

    # Сравнение сигнала датчика и оценки наблюдателя
    save_plot(
        det["time"],
        [det["measured"][:, 1], det["estimated"][:, 1]],
        ["Sensor signal", "Controller estimate"],
        "Sensor and fallback estimate",
        "Time (s)",
        "Joint 2 angle (rad)",
        "fail_operational_estimator.png",
        vertical=2.0,
    )

    # График работы детектора на основе дисперсии остатка
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(det["time"], det["variance"], label="Residual variance")
    ax.axhline(0.05, linestyle="--", label="Detector threshold")
    ax.axvline(2.0, linestyle=":", label="Fault onset")

    if det["metrics"]["Detection_Time_s"] != "":
        ax.axvline(
            det["metrics"]["Detection_Time_s"],
            linestyle="--",
            label="Detection time",
        )

    ax.set(
        title="Fail-Operational detector",
        xlabel="Time (s)",
        ylabel="Residual variance",
    )
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "detector_variance.png", dpi=160)
    plt.close(fig)


# Эксперимент 6: отказ исполнительного механизма второго сустава
# После отказа второй привод отключается, а первый продолжает управление.
def experiment_joint_actuator_fault():
    normal = run_loop(duration=DURATION)
    failed = run_loop(actuator_fault=True, duration=DURATION)

    rows = []
    for name, result in [("Normal", normal), ("Joint 2 actuator failure", failed)]:
        rows.append({"Mode": name, **result["metrics"]})
    write_csv("joint_actuator_fault.csv", rows)

    save_plot(
        failed["time"],
        [normal["q"][:, 0], failed["q"][:, 0]],
        ["Normal operation", "Degraded operation after Joint 2 failure"],
        "Joint 1: normal and degraded operation",
        "Time (s)",
        "Angle (rad)",
        "joint_actuator_fault.png",
        vertical=2.0,
    )

    save_plot(
        failed["time"],
        [normal["q"][:, 1], failed["q"][:, 1]],
        ["Normal operation", "Joint 2 actuator disabled"],
        "Joint 2 actuator failure",
        "Time (s)",
        "Angle (rad)",
        "joint2_actuator_fault.png",
        vertical=2.0,
    )


# Последовательный запуск всех экспериментов
def main():
    print("Physical AI Lab 1 — Variant 8")

    experiment_baseline()
    experiment_control()
    experiment_frequency()
    experiment_delay()
    experiment_fail_operational()
    experiment_joint_actuator_fault()

    print("Эксперименты завершены. See results/.")


if __name__ == "__main__":
    main()