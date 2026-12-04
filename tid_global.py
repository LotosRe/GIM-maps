r"""Глобальная периодическая неоднородность: синус вдоль долготы.

КАК ЗАПУСТИТЬ
1. Измените параметры и ionex_path ниже; map_index=0 выбирает первую TEC-карту.
2. Запустите весь файл кнопкой Run Python File в VS Code либо из PowerShell:
   & 'D:\CODE\Task_4_rms\.venv\Scripts\python.exe' 'D:\CODE\tid_global.py'
   Для другого Python нужны numpy и matplotlib. tid_injector.py должен лежать рядом.
3. PNG «до/после» и JSON появятся в D:\CODE\Maps.
   Рядом с каждым gim_after_XXXX.png сохраняется gim_after_XXXX.npz: массив GIM+TID
   под ключом gim_plus_tid (TECU), оси lat_deg/lon_deg, source_epoch_utc и time_s.
   after: 0000, 0001, ...; original_gim/provenance: без номера, затем _01, _02, ...
   При повторном запуске номера продолжаются, прежние файлы сохраняются.
   Для каждого времени также сохраняется tid_XXXX.png — чистое возмущение
   на всех узлах, без фона GIM; шкала jet от -A до +A общая для серии.

ФОРМА НЕОДНОРОДНОСТИ
TID(lat,lon,t) = I_region(lat,lon)*A*sin(2*pi*wrap180(lon-center_lon-shift_deg(t))/L_deg)
I_region=1 внутри lat_range_deg/lon_range_deg, включая границы; снаружи 0.
None по оси означает всю ось. Область неподвижна даже при dynamic=True.
wrap180(x) = ((x+180) % 360)-180
r_km = 6371 + ionosphere_height_km
L_deg = period                    при period_unit="deg"
L_deg = (180/pi)*period/r_km       при period_unit="km"
shift_deg(t) = 0                  при dynamic=False
shift_deg(t) = (180/pi)*speed_m_s*t/(1000*r_km) при dynamic=True

Это синусоида по долготе внутри выбранной области, без Gaussian и затухания.
В точке нулевой фазы (lon=center_lon+shift_deg) TID=0.
A=amplitude — амплитуда в TECU. Волна направлена вдоль долготы на восток.
При положительном formation_time_s вместо A используется A*g(t). Множитель растёт
от 0 в эпоху map_index до 1 через formation_time_s секунд по formation_profile.
В движущемся режиме сдвиг фазы начинается в эпоху map_index.
Скорость задаёт угловой сдвиг через радиус сферы, без множителя cos(latitude).
Вычисления выполняются только в исходных узлах GIM, без интерполяции.
Для динамики укажите speed_m_s и time_s либо параметры серии ниже.
Если J=2*A*abs(sin(2*pi*180/L_deg)) > 0.1*A, выводится красное предупреждение
о скачке на разрезе фазы. Значение J записывается в JSON; расчёт продолжается.
"""
from pathlib import Path
from tid_injector import Config, run

# ---------- Parameters of the synthetic TID ----------
dynamic = True                     # True: восточный сдвиг по долготе; False: статика
amplitude = 20.0                     # Полная амплитуда, TECU. None отключает TID.
period = 40.0                        # Period of the TID in degrees or kilometers
period_unit = "deg"                  # "deg" or "km"
center_lon = 0                  # Longitude of the TID center
lat_range_deg = (40.0, 80.0)      # Включая границы; None — все широты
lon_range_deg = None             # Все долготы; (170,-170) — через шов
ionosphere_height_km = 300.0         # Height of maximum ionization
speed_m_s = 800                    # Required only when dynamic=True speed is calculated on the sphere, without cos(latitude) factor

# ---------- Time: seconds after the epoch selected by map_index ----------
# Static GIM holds the background at the first requested time; Dynamic GIM follows every frame.
formation_time_s = None            # Секунды от эпохи map_index до полной амплитуды. None или 0 отключает рост.
formation_profile = None           # При включённом TID и времени > 0 явно выберите "linear", "half_cosine" или "exponential".
time_s = None                       # Single state, seconds relative to t=0
time_start_s = 0                 # Series: time_s must be None
time_step_s = 200
n_time_steps = 6

# ---------- Choose the input numerical map and output directory ----------
background_mode = "static"       # "static" (Static GIM) or "dynamic" (Dynamic GIM)
ionex_path = r"D:\CODE\Task_1_data\GFZ0OPSFIN_20240010000_01D_02H_ION.IOX.gz"                   # e.g. Path(r"D:\maps\input.ionex.gz")
# ionex_path also accepts [r'D:\data\previous.INX.gz', r'D:\data\current.INX.gz', r'D:\data\next.INX.gz'].
# With a list, map_index selects the merged chronological series; its epoch is t=0.
map_index = 0                    # 0-based TEC map index; its UTC epoch defines t=0
output_dir = Path(r"D:\CODE\Maps")  # Общая папка результатов всех запусков


def main():
    try:
        settings=Config(
            localized=False, dynamic=dynamic, amplitude=amplitude,
            period=period, period_unit=period_unit, center_lon=center_lon,
            lat_range_deg=lat_range_deg, lon_range_deg=lon_range_deg,
            ionosphere_height_km=ionosphere_height_km, speed_m_s=speed_m_s,
            time_s=time_s, time_start_s=time_start_s, time_step_s=time_step_s,
            n_time_steps=n_time_steps, ionex_path=ionex_path,
            formation_time_s=formation_time_s, formation_profile=formation_profile,
            map_index=map_index, output_dir=output_dir,
            background_mode=background_mode,
        )
        manifest=run(settings)
    except (ValueError, TypeError, OSError, OverflowError) as error:
        raise SystemExit(f"TID error: {error}")
    print(f"TID complete: {manifest}")


if __name__ == "__main__":
    main()
