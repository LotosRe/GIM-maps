r"""Локальный волновой пакет: синус с двумерной гауссовой огибающей.

КАК ЗАПУСТИТЬ
1. Ниже записаны параметры опыта Task_6/run_0005; map_index=0 выбирает первую TEC-карту CODE.
2. Запустите весь файл кнопкой Run Python File в VS Code либо из PowerShell:
   & 'D:\CODE\Task\Task_4_rms\.venv\Scripts\python.exe' 'D:\CODE\tid_localized.py'
   Для другого Python нужны numpy и matplotlib. tid_injector.py должен лежать рядом.
3. PNG «до/после» и JSON появятся в D:\CODE\Maps.
   Рядом с каждым gim_after_XXXX.png сохраняется gim_after_XXXX.npz: массив GIM+TID
   под ключом gim_plus_tid (TECU), оси lat_deg/lon_deg, source_epoch_utc и time_s.
   after: 0000, 0001, ...; original_gim/provenance: без номера, затем _01, _02, ...
   При повторном запуске номера продолжаются, прежние файлы сохраняются.
   Для каждого времени также сохраняется tid_XXXX.png — чистое возмущение
   на всех узлах, без фона GIM; шкала jet от -A до +A общая для серии.

РЕЖИМ ГЕОМЕТРИИ (local_geometry)
"spherical" — прежняя сферическая модель с центром center_lat/center_lon (по умолчанию).
"equatorial_template" — та же сферическая модель, но сначала с центром (0°,0°),
включая исходный азимут, Gaussian и всю сферическую динамику. Затем аналитическое
поле сдвигается в координатах карты, без поправки cos(center_lat):
    TID(lat,lon,t) = F_eq(lat-center_lat, wrap180(lon-center_lon), t).
Это не плоский поворот и не интерполяция готовой матрицы. На разных широтах
сохраняется рисунок эталона на карте для одного времени; расстояния и скорости
в физических километрах на целевой широте не сохраняются. period в km и speed_m_s
относятся к эталонной сфере радиуса 6371+ionosphere_height_km.
center_lat/center_lon задают начальное размещение; динамика внутри F_eq остаётся
сферической и может менять вид эталона во времени. Долгота циклична.
Часть сдвинутого пакета за пределами широт от −90° до +90° отсекается.
Внутри карты значения берутся из сдвинутого шаблона. Если пакет целиком
вышел за границу, в кадре остаётся фон.

ФОРМА НЕОДНОРОДНОСТИ (spherical; также эталон F_eq для equatorial_template)
TID(p,t) = A*sin(2*pi*s(p')/L_rad)*G(d_parallel;R_parallel,sigma_parallel)*G(d_perp;R_perp,sigma_perp)
s(p') = atan2(p' dot u0, p' dot p0)
p0 — единичный вектор начального центра; u0 — единичный касательный вектор
азимута (0° — север, 90° — восток); p — единичный вектор узла GIM.
d_parallel = rad2deg(atan2(p' dot u0,p' dot p0)).
d_perp = rad2deg(asin(p' dot k0)), k0=p0 cross u0.
R_parallel=halfwidth_parallel_deg; R_perp=halfwidth_perp_deg.
Все d и R — градусы; sigma=R/gaussian_edge_nsigma.
G(d;R,sigma) = (exp(-d*d/(2*sigma*sigma))-exp(-R*R/(2*sigma*sigma)))
              / (1-exp(-R*R/(2*sigma*sigma))) при |d|<=R; иначе G=0.
G=1 в центре, плавно достигает 0 на границе, вне области строго равна 0.
Область |d_parallel|<=R_parallel, |d_perp|<=R_perp включает границы.
Вся область движется с пакетом; неподвижные границы широты/долготы не задаются.

r_km=6371+ionosphere_height_km; L_rad=period*pi/180 для deg, period/r_km для km.
В статике p'=p. В динамике p'=Q(t)^T*p, где Q — единый поворот сферы вокруг
оси p0 cross u0 на угол speed_m_s*t/(1000*r_km). Волна и огибающая движутся
вместе, форма пакета сохраняется; в текущем математическом центре TID=0.
A=amplitude в TECU — амплитуда синуса до умножения на огибающую.
Максимум модуля локального пакета может быть меньше A из-за огибающей.
При положительном formation_time_s вместо A используется A*g(t). Множитель растёт
от 0 в эпоху map_index до 1 через formation_time_s секунд по formation_profile.
В движущемся режиме пакет переносится уже во время формирования.
В динамике укажите скорость и время либо параметры серии.
Поле вычисляется только в исходных узлах GIM, без интерполяции. При совпадении
используемого узла с особой точкой atan2(0,0) применяется s=0 с записью в JSON.
"""
from pathlib import Path
from tid_injector import Config, run

# Task_6/run_0005: период 45°, ширина пакета 120° по долготе и 30° по широте.
# Область 30–60° с. ш., 162.5–42.5° з. д.; выход пакета за маску согласован отдельно.
# Для реконструкции запустите Task/Task_6_localreconstruct/run_experiment.py.
# Прямой запуск этого файла сохраняет карты в Maps.
# ---------- Parameters of the synthetic TID ----------
tid_shape = "sine"                    # "sine", "gaussian_anomaly", "plume", "radial_wave"
plume_axis_points = None              # [(lat_deg, lon_deg, amplitude_tecu, sigma_km), ...]
plume_end_taper_km = None             # Same taper length at both ends, up to half the axis length
radial_sigma_km = None                # Width of the radial Gaussian envelope, km
radial_phase_deg = None               # Initial phase, degrees
radial_phase_speed_m_s = None         # Phase speed, m/s; separate from the envelope
radial_initial_radius_km = 0.0        # Initial envelope center, km
radial_group_speed_m_s = 0.0          # Envelope speed, m/s; 0 with r0=0 gives a fixed envelope
radial_taper_inner_nsigma = 2.0       # Gaussian is unmodified up to this q
radial_taper_outer_nsigma = 3.0       # Zero from this q onward

localized = True                     # If True, the TID is localized in latitude/longitude; otherwise it is global.
local_geometry = "equatorial_template"          # "spherical" or "equatorial_template"; see formulas above
dynamic = True                      # If True, the TID moves with speed_m_s along propagation_azimuth_deg; otherwise it is static.
amplitude = 60                     # TECU, со знаком для пятна. Шлейф берёт амплитуды из вершин. None отключает TID.
period = 30.0                        # Period of the TID in degrees or kilometers
period_unit = "deg"                  # "deg" or "km"
center_lat = 45                  # Latitude of the TID center
center_lon = -102.5               # Longitude of the TID center
propagation_azimuth_deg = 90      # Static None -> 90 (east); dynamic requires an explicit azimuth
ionosphere_height_km = 300.0         # Height of maximum ionization
speed_m_s = 600                  # Required only when dynamic=True
halfwidth_perp_deg = 15.0          # Поперёк направления пакета, градусы
halfwidth_parallel_deg = 40.0     # Вдоль направления пакета: полная ширина 120°
gaussian_edge_nsigma = 2.0           # sigma = halfwidth / gaussian_edge_nsigma

# ---------- Time: seconds after the epoch selected by map_index ----------
# Static GIM holds the background at the first requested time; Dynamic GIM follows every frame.
formation_time_s = 600            # Секунды от эпохи map_index до полной амплитуды. None или 0 отключает рост.
formation_profile = 'linear'           # При включённом TID и времени > 0 явно выберите "linear", "half_cosine" или "exponential".
time_s = None                       # Single state, seconds relative to t=0
time_start_s = 0                 # Series: time_s must be None
time_step_s = 200                 # Series: time_s must be None
n_time_steps = 8                  # 20:00..23:30 UTC, every 30 minutes

# ---------- Choose the input numerical map and output directory ----------
background_mode = "dynamic"       # "static" (Static GIM) or "dynamic" (Dynamic GIM)
data_dir = Path(r'D:\CODE')
ionex_path = data_dir / 'COD0OPSFIN_20240010000_01D_01H_GIM.INX.gz'
# ionex_path also accepts [r'D:\data\previous.INX.gz', r'D:\data\current.INX.gz', r'D:\data\next.INX.gz'].
# With a list, map_index selects the merged chronological series; its epoch is t=0.
map_index = 0                    # 0-based TEC map index; its UTC epoch defines t=0
output_dir = Path(r"D:\CODE\Maps")  # Общая папка результатов всех запусков


def main():
    try:
        settings={name:globals()[name] for name in Config.__dataclass_fields__ if name not in ('lat_range_deg','lon_range_deg')}
        manifest=run(Config(**settings))
    except (ValueError, TypeError, OSError, OverflowError) as error:
        raise SystemExit(f"TID error: {error}")
    print(f"TID complete: {manifest}")


if __name__ == "__main__":
    main()
