"""Дискретно-подієва імітаційна модель ділянки обробного цеху з одноразовою доробкою.

Курсова робота з дисципліни «Імітаційне моделювання управляючих систем»,
тема №30, виконавець Жуков В. В., група ІС-33.

Модель відтворює постановку задачі (підрозділ 1.2), мережу масового обслуговування
(підрозділ 2.1) та мережу Петрі (підрозділ 2.2). Модельний час просувається до
найближчої події, стан змінюється подієвим способом. Одиниця модельного часу — хвилина.

Вимоги: Python >= 3.10, numpy >= 1.20, scipy >= 1.7.

Приклади запуску (файл: workshop_rework_simulation.py):
    python <файл> run                      # контрольний прогін (зерно 2026)
    python <файл> run --runs 100           # серія зі 100 прогонів, довірчі інтервали
    python <файл> run --a 45 --p1 0.6 --rework-machine 1 --runs 40 --n-exits 2000
    python <файл> run --trace 40           # протокол перших 40 подій
    python <файл> test                     # верифікаційні тести (підрозділ 2.4)
    python <файл> experiments --out results  # усі експерименти розділів 2.4 і 3

Структура програми:
    1. Параметри, деталі, верстати — структури даних моделі (dataclasses).
    2. DiscreteEventModel — календар подій, обробники ARRIVAL і FINISH,
       перевірка інваріантів мережі Петрі, збір статистики.
    3. Серії прогонів і аналітичні оцінки мережі масового обслуговування.
    4. Верифікаційні тести (підрозділ 2.4).
    5. Статистична обробка факторного експерименту (підрозділ 3.2).
    6. Експерименти розділів 2.4 і 3 (результати зберігаються в JSON).
    7. Інтерфейс командного рядка.
"""

from __future__ import annotations

# Стандартна бібліотека Python:
#   argparse — розбір аргументів командного рядка;
#   heapq — двійкова купа, на якій побудовано календар подій;
#   deque — двобічна черга для черг Q1 і Q2 (додавання і вилучення за O(1));
#   dataclasses — компактні структури параметрів, деталей і результатів;
#   itertools — перебір точок і взаємодій факторного плану.
import argparse
import heapq
import json
import math
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from itertools import combinations, product
from pathlib import Path
from typing import Deque

# Сторонні бібліотеки: NumPy — генератор PCG64 і масиви; SciPy — квантилі
# розподілів Стьюдента, Фішера і нормального для статистичних перевірок.
import numpy as np
from scipy import stats

# ---------------------------------------------------------------------------
# 1. Параметри, деталі, верстати
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Parameters:
    """Вхідні змінні та параметри моделі (таблиця 1.1 пояснювальної записки).

    Об'єкт незмінний (frozen=True): для кожного варіанта експерименту створюється
    копія через dataclasses.replace, тому параметри прогону не можуть випадково
    змінитися під час моделювання.
    """

    a: float = 50.0  # середній інтервал між надходженнями заготовок, хв
    p1: float = 0.70  # імовірність направлення заготовки на верстат В1
    b1: float = 40.0  # середній час обробки на В1, хв
    b2: float = 60.0  # середній час обробки на В2, хв
    q1: float = 0.10  # імовірність браку після первинної обробки на В1
    q2: float = 0.15  # імовірність браку після первинної обробки на В2
    qr: float = 0.15  # імовірність браку після доробки (списання)
    n_exits: int = 500  # кількість виходів у вибірці прогону (N)
    warmup_exits: int = 0  # кількість виходів перехідного періоду, що вилучаються (L)
    discipline: str = "FIFO"  # FIFO або PRIORITY (доробка перед новими на В2)
    rework_machine: int = 2  # верстат доробки R: 1 або 2
    seed: int = 2026  # зерно генератора псевдовипадкових чисел
    check_invariants: bool = True  # перевіряти (2.11)–(2.12) після кожної події
    trace_limit: int = 0  # кількість подій, що записуються в протокол
    record_cycles: int = 0  # скільки перших часів циклу зберегти (аналіз розгону)

    def validate(self) -> None:
        """Перевірка допустимості параметрів перед запуском прогону."""
        if min(self.a, self.b1, self.b2) <= 0:
            raise ValueError("Часові параметри мають бути додатними")
        for name in ("p1", "q1", "q2", "qr"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"Імовірність {name} має бути в межах [0; 1]")
        if self.n_exits < 1 or self.warmup_exits < 0:
            raise ValueError("N має бути додатним, L — невід'ємним")
        if self.discipline not in ("FIFO", "PRIORITY"):
            raise ValueError("Дисципліна черги: FIFO або PRIORITY")
        if self.rework_machine not in (1, 2):
            raise ValueError("Верстат доробки: 1 або 2")
        if self.trace_limit < 0 or self.record_cycles < 0:
            raise ValueError("Довжина протоколу не може бути від'ємною")


@dataclass
class Part:
    """Маркер деталі: номер, час надходження, ознака доробки, власні випадкові числа.

    Випадкові числа деталі генеруються один раз у момент її надходження. Тому за
    однакового зерна деталь з тим самим номером має однакові трудомісткість і
    результати контролю в усіх варіантах управління (метод спільних випадкових чисел).
    """

    number: int
    arrived_at: float
    u_route: float  # рівномірне число для вибору верстата первинної обробки
    e_first: float  # Exp(1) для первинної обробки
    u_ctrl1: float  # рівномірне число для первинного контролю
    e_second: float  # Exp(1) для доробки
    u_ctrl2: float  # рівномірне число для контролю після доробки
    queued_at: float = 0.0  # момент постановки в чергу (для обчислення очікування)
    rework: bool = False  # колір маркера c: False — первинна, True — доробка


@dataclass
class Machine:
    """Вузол мережі: черга, стан каналу та накопичувачі статистики.

    Поле current відповідає позиціям мережі Петрі: номер деталі — маркер у B_i,
    None — ресурсний маркер в A_i (верстат вільний).
    """

    queue: Deque[int] = field(default_factory=deque)
    current: int | None = None  # деталь в обробці; None — верстат вільний
    queue_area: float = 0.0  # інтеграл довжини черги за часом
    busy_time: float = 0.0  # інтеграл індикатора зайнятості
    wait_sum: float = 0.0  # сума очікувань усіх операцій
    starts: int = 0  # кількість розпочатих операцій
    wait_sum_rework: float = 0.0  # сума очікувань деталей на доробці
    starts_rework: int = 0  # кількість операцій доробки
    queue_max: int = 0  # максимальна довжина черги у вибірці


@dataclass(frozen=True)
class Result:
    """Вихідні змінні одного прогону (таблиця 1.2 пояснювальної записки).

    Часові середні обчислено за формулами (2.15)–(2.16) лише для вибірки, тобто
    після вилучення перехідного періоду з L виходів.
    """

    seed: int
    observed_from_min: float
    duration_min: float
    arrivals: int
    completed: int
    good: int
    scrap: int
    reworked_completed: int
    unfinished: int
    utilization_b1: float
    utilization_b2: float
    mean_queue_b1: float
    mean_queue_b2: float
    max_queue_b1: int
    max_queue_b2: int
    mean_wait_b1_min: float
    mean_wait_b2_min: float
    mean_wait_b2_rework_min: float
    mean_wait_b2_primary_min: float
    mean_cycle_min: float
    mean_wip: float
    share_reworked: float
    share_scrap: float
    good_per_hour: float
    events: int


# ---------------------------------------------------------------------------
# 2. Дискретно-подієва модель
# ---------------------------------------------------------------------------


class DiscreteEventModel:
    """Календар подій: (момент, пріоритет, порядковий номер, тип, верстат).

    Події: ARRIVAL — надходження заготовки; FINISH — завершення обробки на В1 або В2.
    За однакового моменту завершення обробляється раніше за надходження.
    Метод спільних випадкових чисел: інтервали надходжень беруться з окремого потоку,
    а кожна деталь у момент надходження отримує власний набір із п'яти чисел.
    Тому різні варіанти управління за однакового зерна обробляють ту саму
    послідовність заготовок із тими самими «трудомісткостями» та результатами контролю.
    """

    def __init__(self, params: Parameters):
        params.validate()
        self.p = params
        # Два незалежні потоки випадкових чисел з одного зерна (SeedSequence.spawn):
        # перший — інтервали між надходженнями, другий — атрибути деталей.
        arrival_seq, part_seq = np.random.SeedSequence(params.seed).spawn(2)
        self.rng_arrival = np.random.default_rng(arrival_seq)
        self.rng_part = np.random.default_rng(part_seq)
        # Модельний час, лічильник запланованих подій і календар майбутніх подій C.
        self.t = 0.0
        self.serial = 0
        self.events: list[tuple[float, int, int, str, int]] = []
        # Вузли мережі: 1 — черга Q1 і верстат В1, 2 — черга Q2 і верстат В2.
        self.machines = {1: Machine(), 2: Machine()}
        # Деталі, що зараз перебувають на ділянці (у чергах або в обробці).
        self.active: dict[int, Part] = {}
        # Загальні лічильники (з урахуванням перехідного періоду) для балансу (2.12).
        self.arrivals = 0
        self.exits = 0  # усі виходи з ділянки (з розгоном)
        self.good_total = 0
        self.scrap_total = 0
        # Статистика вибірки (після вилучення L виходів перехідного періоду)
        self.obs_from = 0.0
        self.obs_good = 0
        self.obs_scrap = 0
        self.obs_reworked = 0
        self.cycle_sum = 0.0
        self.wip_area = 0.0
        self.processed_events = 0
        # Протокол подій (додаток 4) і часи циклу перших деталей (метод Велча).
        self.trace: list[dict] = []
        self.cycles: list[float] = []
        # Перше надходження через τ = a·E, E ~ Exp(1), формула (2.14).
        self._schedule(self.p.a * self.rng_arrival.exponential(), "ARRIVAL", 0)

    # --- службові процедури -------------------------------------------------
    def _schedule(self, when: float, kind: str, machine: int) -> None:
        """Додає подію в календар (двійкову купу heapq).

        Елемент купи — кортеж (момент, пріоритет, порядковий номер, тип, верстат).
        Купа порівнює кортежі поелементно, тому за рівного моменту першою береться
        подія з меншим пріоритетом (FINISH = 0, ARRIVAL = 1), а за рівних моменту і
        пріоритету — подія, запланована раніше (менший порядковий номер).
        """
        if when < self.t:
            raise AssertionError("Подію заплановано в минулому")
        self.serial += 1
        order = 0 if kind == "FINISH" else 1
        heapq.heappush(self.events, (when, order, self.serial, kind, machine))

    def _advance_time(self, when: float) -> None:
        """Просуває модельний час до моменту події, оновлюючи площі (2.13).

        Між подіями стан моделі незмінний, тому площа під траєкторією кожного
        показника зростає на добуток його поточного значення на інтервал часу dt.
        """
        dt = when - self.t
        if dt < 0:
            raise AssertionError("Модельний час зменшився")
        for m in self.machines.values():
            # Площа під довжиною черги і під індикатором зайнятості верстата.
            m.queue_area += len(m.queue) * dt
            m.busy_time += (m.current is not None) * dt
        # Площа під кількістю деталей на ділянці (для K за формулою Літтла).
        self.wip_area += len(self.active) * dt
        self.t = when

    def _reset_statistics(self) -> None:
        """Вилучення перехідного періоду: обнулення накопичувачів після L виходів.

        Момент obs_from запам'ятовується як початок вибірки; максимум черги
        починається з її поточної довжини, а не з нуля.
        """
        self.obs_from = self.t
        for m in self.machines.values():
            m.queue_area = m.busy_time = m.wait_sum = m.wait_sum_rework = 0.0
            m.starts = m.starts_rework = 0
            m.queue_max = len(m.queue)
        self.wip_area = 0.0
        self.cycle_sum = 0.0
        self.obs_good = self.obs_scrap = self.obs_reworked = 0

    def _note(self, kind: str, machine: int, part: int | None, action: str) -> None:
        """Запис рядка протоколу трасування (додаток 4), поки не вичерпано ліміт."""
        if len(self.trace) < self.p.trace_limit:
            self.trace.append(
                {
                    "t": round(self.t, 3),
                    "event": kind,
                    "machine": f"В{machine}" if machine else "—",
                    "part": part,
                    "action": action,
                    "Q1": len(self.machines[1].queue),
                    "Q2": len(self.machines[2].queue),
                    "B1": int(self.machines[1].current is not None),
                    "B2": int(self.machines[2].current is not None),
                    "exits": self.exits,
                }
            )

    # --- обробка ресурсів ---------------------------------------------------
    def _start(self, part_id: int, number: int) -> None:
        """Початок обробки деталі на верстаті (перехід s_i мережі Петрі).

        Фіксується час очікування деталі в черзі, а подія FINISH планується через
        b_i·E, де E — власне експоненційне число деталі: E1 для первинної обробки,
        E2 для доробки (формула (2.14)).
        """
        m = self.machines[number]
        if m.current is not None:
            raise AssertionError("Верстат уже зайнятий")
        part = self.active[part_id]
        # Очікування = поточний момент мінус момент постановки в чергу.
        wait = self.t - part.queued_at
        m.wait_sum += wait
        m.starts += 1
        if part.rework:
            m.wait_sum_rework += wait
            m.starts_rework += 1
        m.current = part_id
        # Тривалість обробки: середній час верстата × власне Exp(1) деталі.
        mean_service = self.p.b1 if number == 1 else self.p.b2
        unit = part.e_second if part.rework else part.e_first
        self._schedule(self.t + mean_service * unit, "FINISH", number)

    def _dispatch(self, number: int) -> None:
        """Вибір наступної деталі з черги вільного верстата (FIFO або PRIORITY).

        За FIFO береться найдавніша деталь черги. За PRIORITY на В2 спочатку
        береться найдавніша деталь з ознакою доробки; обробка, що вже почалася,
        не переривається (безпріоритетне переривання).
        """
        m = self.machines[number]
        # Нічого не робимо, якщо верстат зайнятий або черга порожня.
        if m.current is not None or not m.queue:
            return
        if number == 2 and self.p.discipline == "PRIORITY":
            rework_id = next((pid for pid in m.queue if self.active[pid].rework), None)
            if rework_id is not None:
                m.queue.remove(rework_id)  # FIFO всередині класу доробки
                self._start(rework_id, number)
                return
        self._start(m.queue.popleft(), number)

    def _enter(self, part: Part, number: int) -> None:
        """Постановка деталі в чергу верстата з негайною спробою почати обробку.

        Максимум черги оновлюється лише тоді, коли верстат зайнятий: якщо він
        вільний, деталь одразу переходить в обробку і в черзі не затримується.
        """
        m = self.machines[number]
        part.queued_at = self.t
        m.queue.append(part.number)
        m.queue_max = (
            max(m.queue_max, len(m.queue)) if m.current is not None else m.queue_max
        )
        self._dispatch(number)

    def _leave(self, part: Part, scrapped: bool) -> None:
        """Вихід деталі з ділянки на склад (scrapped=False) або у відходи (True).

        Деталі перехідного періоду (перші L виходів) враховуються лише в загальних
        лічильниках; після L-го виходу накопичувачі статистики обнуляються.
        """
        self.exits += 1
        if scrapped:
            self.scrap_total += 1
        else:
            self.good_total += 1
        # Статистика вибірки: лише деталі, що вийшли після перших L.
        if self.exits > self.p.warmup_exits:
            self.obs_good += not scrapped
            self.obs_scrap += scrapped
            self.obs_reworked += part.rework
            self.cycle_sum += self.t - part.arrived_at
        # Часи циклу перших деталей прогону для методу Велча (підрозділ 3.1).
        if len(self.cycles) < self.p.record_cycles:
            self.cycles.append(self.t - part.arrived_at)
        del self.active[part.number]
        if self.exits == self.p.warmup_exits:
            self._reset_statistics()

    # --- обробники подій -----------------------------------------------------
    def _on_arrival(self) -> str:
        """Обробник події ARRIVAL (перехід t_0 і конфлікт r_1/r_2 мережі Петрі).

        Створює деталь, вибирає верстат первинної обробки, ставить деталь у чергу
        і планує наступне надходження. Повертає опис дії для протоколу.
        """
        self.arrivals += 1
        # П'ять власних рівномірних чисел деталі: u_м, u для E1, u1, u для E2, u2.
        u = self.rng_part.random(5)
        part = Part(
            number=self.arrivals,
            arrived_at=self.t,
            u_route=u[0],
            e_first=-math.log1p(-u[1]),
            u_ctrl1=u[2],
            e_second=-math.log1p(-u[3]),
            u_ctrl2=u[4],
        )
        self.active[part.number] = part
        # Конфлікт r1/r2: верстат В1 з імовірністю p1, інакше В2.
        number = 1 if part.u_route < self.p.p1 else 2
        self._enter(part, number)
        started = self.machines[number].current == part.number
        # Наступне надходження через a·E з окремого потоку інтервалів.
        self._schedule(self.t + self.p.a * self.rng_arrival.exponential(), "ARRIVAL", 0)
        where = f"обробка на В{number}" if started else f"черга Q{number}"
        return f"деталь {part.number} → {where}"

    def _on_finish(self, number: int) -> str:
        """Обробник події FINISH на верстаті number (рисунок Д2.1).

        Верстат звільняється (перехід f_i), деталь проходить контроль: після
        первинної обробки вона придатна або з імовірністю q_i отримує ознаку
        доробки і стає в чергу верстата R (переходи g_1, d_1, g_2, d_2); після
        доробки вона придатна або списується з імовірністю q_д (переходи g_3, z).
        Потім вільний верстат бере наступну деталь зі своєї черги.
        """
        m = self.machines[number]
        part_id = m.current
        if part_id is None:
            raise AssertionError("Завершення без деталі в обробці")
        # Звільнення верстата: ресурсний маркер повертається в A_i.
        m.current = None
        part = self.active[part_id]
        # Контроль після первинної обробки (деталь ще не доопрацьовувалась).
        if not part.rework:
            q = self.p.q1 if number == 1 else self.p.q2
            # Брак з імовірністю q_i: ознака доробки і постановка в чергу верстата R.
            if part.u_ctrl1 < q:
                part.rework = True
                self._enter(part, self.p.rework_machine)
                action = f"деталь {part_id}: брак → доробка на В{self.p.rework_machine}"
            else:
                self._leave(part, scrapped=False)
                action = f"деталь {part_id}: придатна → склад"
        else:
            # Контроль після доробки: списання з імовірністю q_д;
            # повторної доробки немає.
            scrapped = part.u_ctrl2 < self.p.qr
            self._leave(part, scrapped=scrapped)
            action = (
                f"деталь {part_id} після доробки → {'відходи' if scrapped else 'склад'}"
            )
        # Звільнений верстат одразу бере наступну деталь зі своєї черги.
        self._dispatch(number)
        return action

    def _check_invariants(self) -> None:
        """Ресурсні інваріанти (2.11) та баланс деталей (2.12).

        Перевіряється, що кількість надходжень дорівнює сумі виходів і деталей на
        ділянці, кожна активна деталь перебуває рівно в одному місці (черга або
        верстат) і жоден верстат не простоює за непорожньої черги.
        """
        in_queues = [pid for m in self.machines.values() for pid in m.queue]
        in_service = [
            m.current for m in self.machines.values() if m.current is not None
        ]
        if self.arrivals != self.good_total + self.scrap_total + len(self.active):
            raise AssertionError("Порушено баланс деталей")
        if len(in_queues) + len(in_service) != len(self.active):
            raise AssertionError("Деталь загублена або продубльована")
        if set(in_queues) | set(in_service) != set(self.active):
            raise AssertionError("Невідповідність множини активних деталей")
        for m in self.machines.values():
            if m.current is None and m.queue:
                raise AssertionError("Вільний верстат за непорожньої черги")

    def run(self) -> Result:
        """Головний цикл імітації (рисунок 2.3): прогін триває до L + N виходів."""
        target = self.p.warmup_exits + self.p.n_exits
        while self.exits < target:
            if not self.events:
                raise RuntimeError("Календар подій спорожнів")
            # Найближча подія календаря, формула (2.13).
            when, _, _, kind, number = heapq.heappop(self.events)
            # Оновлення площ і перехід модельного часу до моменту події.
            self._advance_time(when)
            if kind == "ARRIVAL":
                action = self._on_arrival()
                self._note(kind, 0, self.arrivals, action)
            else:
                part_id = self.machines[number].current
                action = self._on_finish(number)
                self._note(kind, number, part_id, action)
            self.processed_events += 1
            if self.p.check_invariants:
                self._check_invariants()
        return self._result()

    def _result(self) -> Result:
        """Обчислення вихідних змінних вибірки за формулами (2.15)–(2.16)."""
        # Тривалість вибірки τ_сп = t_кін − t_L.
        duration = self.t - self.obs_from
        n = self.obs_good + self.obs_scrap
        b1, b2 = self.machines[1], self.machines[2]
        primary_starts_b2 = b2.starts - b2.starts_rework
        return Result(
            seed=self.p.seed,
            observed_from_min=self.obs_from,
            duration_min=duration,
            arrivals=self.arrivals,
            completed=n,
            good=self.obs_good,
            scrap=self.obs_scrap,
            reworked_completed=self.obs_reworked,
            unfinished=len(self.active),
            utilization_b1=b1.busy_time / duration,
            utilization_b2=b2.busy_time / duration,
            mean_queue_b1=b1.queue_area / duration,
            mean_queue_b2=b2.queue_area / duration,
            max_queue_b1=b1.queue_max,
            max_queue_b2=b2.queue_max,
            mean_wait_b1_min=b1.wait_sum / b1.starts if b1.starts else 0.0,
            mean_wait_b2_min=b2.wait_sum / b2.starts if b2.starts else 0.0,
            mean_wait_b2_rework_min=(
                b2.wait_sum_rework / b2.starts_rework if b2.starts_rework else 0.0
            ),
            mean_wait_b2_primary_min=(
                (b2.wait_sum - b2.wait_sum_rework) / primary_starts_b2
                if primary_starts_b2
                else 0.0
            ),
            mean_cycle_min=self.cycle_sum / n,
            mean_wip=self.wip_area / duration,
            share_reworked=self.obs_reworked / n,
            share_scrap=self.obs_scrap / n,
            good_per_hour=60.0 * self.obs_good / duration,
            events=self.processed_events,
        )


# ---------------------------------------------------------------------------
# 3. Серії прогонів та аналітичні оцінки
# ---------------------------------------------------------------------------


def run_series(p: Parameters, runs: int, seed0: int | None = None) -> list[Result]:
    """Незалежні прогони із зернами seed0, seed0 + 1, ..., seed0 + runs − 1.

    Прогони незалежні, бо мають різні зерна. Серії різних варіантів управління
    з однаковим seed0 використовують спільні випадкові числа.
    """
    if runs < 1:
        raise ValueError("Кількість прогонів має бути додатною")
    s0 = p.seed if seed0 is None else seed0
    return [DiscreteEventModel(replace(p, seed=s0 + k)).run() for k in range(runs)]


def ci(values, level: float = 0.95) -> dict:
    """Середнє, стандартне відхилення та довірчий інтервал Стьюдента, формула (2.17).

    Повертає словник: n, mean, sd, квантиль t, напівширину half, межі low/high
    та відносну точність eps_pct = half / mean · 100 % (формула (3.2)).
    """
    v = np.asarray(values, dtype=float)
    n = len(v)
    mean = float(v.mean())
    sd = float(v.std(ddof=1)) if n > 1 else 0.0
    t = float(stats.t.ppf(0.5 + level / 2, n - 1)) if n > 1 else float("nan")
    half = t * sd / math.sqrt(n) if n > 1 else float("nan")
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "t": t,
        "half": half,
        "low": mean - half,
        "high": mean + half,
        "eps_pct": 100 * half / abs(mean) if mean else float("nan"),
    }


def analytic(p: Parameters) -> dict:
    """Стаціонарні характеристики мережі (формули (2.1)–(2.7)) для дисципліни FIFO.

    Для дисципліни PRIORITY на В2 додатково обчислюються очікування класів
    за формулою Кобхема для безпріоритетного переривання (наближення, (2.8)).
    """
    # Інтенсивність надходжень і частка деталей, що потрапляють на доробку (1.5).
    lam = 1.0 / p.a
    p2 = 1.0 - p.p1
    p_rework = p.p1 * p.q1 + p2 * p.q2
    g_rework = lam * p_rework
    # Рівняння балансу потоків (2.1)–(2.2) і кількість відвідувань верстатів.
    if p.rework_machine == 2:
        lam1, lam2 = lam * p.p1, lam * p2 + g_rework
        visits1, visits2 = p.p1, p2 + p_rework
    else:
        lam1, lam2 = lam * p.p1 + g_rework, lam * p2
        visits1, visits2 = p.p1 + p_rework, p2
    rho1, rho2 = lam1 * p.b1, lam2 * p.b2
    res = {
        "lam": lam,
        "lam1": lam1,
        "lam2": lam2,
        "lam_rework": g_rework,
        "rho1": rho1,
        "rho2": rho2,
        "P_rework": p_rework,
        "P_scrap": p_rework * p.qr,
        "stable": rho1 < 1 and rho2 < 1,
    }
    if not res["stable"]:
        return res
    # Формули M/M/1 для кожного вузла (2.4) і час циклу (2.5).
    lq1, lq2 = rho1**2 / (1 - rho1), rho2**2 / (1 - rho2)
    wq1, wq2 = lq1 / lam1, lq2 / lam2
    w1, w2 = p.b1 / (1 - rho1), p.b2 / (1 - rho2)
    T = visits1 * w1 + visits2 * w2
    res.update(
        {
            "Lq1": lq1,
            "Lq2": lq2,
            "Wq1": wq1,
            "Wq2": wq2,
            "W1": w1,
            "W2": w2,
            "T": T,
            "K": lam * T,
            "good_per_hour": 60 * lam * (1 - res["P_scrap"]),
        }
    )
    # Пріоритет доробки на В2: очікування класів за формулою Кобхема (2.8).
    if p.discipline == "PRIORITY" and p.rework_machine == 2:
        sigma_r = g_rework * p.b2  # завантаження класом доробки
        w0 = lam2 * p.b2**2  # W0 = Σλ·E[S²]/2, E[S²] = 2b²
        wq_r = w0 / (1 - sigma_r)
        wq_p = w0 / ((1 - sigma_r) * (1 - rho2))
        T_pr = p.p1 * w1 + p2 * (wq_p + p.b2) + p_rework * (wq_r + p.b2)
        res.update(
            {"Wq2_rework": wq_r, "Wq2_primary": wq_p, "T": T_pr, "K": lam * T_pr}
        )
    return res


# ---------------------------------------------------------------------------
# 4. Верифікаційні тести (підрозділ 2.4)
# ---------------------------------------------------------------------------


def priority_order_test() -> dict:
    """Детермінований тест вибору з черги Q2: [нова 1, доробка 2, нова 3].

    В2 завершує обробку деталі 99; за FIFO має початися обробка деталі 1,
    за PRIORITY — деталі 2 (перша деталь з ознакою доробки).
    """
    out = {}
    for discipline in ("FIFO", "PRIORITY"):
        model = DiscreteEventModel(
            Parameters(discipline=discipline, check_invariants=False)
        )
        model.events.clear()
        model.t = 100.0
        for k, rework in ((1, False), (2, True), (3, False)):
            part = Part(
                k, 0.0, 0.9, 1.0, 0.9, 1.0, 0.9, queued_at=float(k), rework=rework
            )
            model.active[k] = part
            model.machines[2].queue.append(k)
        busy = Part(99, 0.0, 0.9, 1.0, 0.9, 1.0, 0.9, rework=False)
        model.active[99] = busy
        model.machines[2].current = 99
        model.arrivals = 4
        model._on_finish(2)  # завершення поточної операції В2
        out[discipline] = {
            "started": model.machines[2].current,
            "queue_after": list(model.machines[2].queue),
            "preempted": False,
        }
    return out


def verification_tests() -> list[dict]:
    """Тести граничних випадків і дисципліни черги (таблиця 2.2)."""
    rows = []

    def single(label: str, expected: str, **kw) -> None:
        model = DiscreteEventModel(Parameters(seed=2026, **kw))
        r = model.run()
        rows.append(
            {
                "case": label,
                "expected": expected,
                "good": r.good,
                "scrap": r.scrap,
                "reworked": r.reworked_completed,
                "unfinished": r.unfinished,
                "arrivals": r.arrivals,
                # Кількість розпочатих операцій доробки на кожному верстаті
                # (перевіряє, що доробка виконується лише на верстаті R).
                "rework_starts_b1": model.machines[1].starts_rework,
                "rework_starts_b2": model.machines[2].starts_rework,
                "params": kw,
            }
        )

    single(
        "Брак 0 % (q1 = q2 = qr = 0)",
        "без доробок і відходів",
        q1=0.0,
        q2=0.0,
        qr=0.0,
        n_exits=150,
    )
    single(
        "Брак 100 % (q1 = q2 = qr = 1)",
        "усі деталі доробляються і списуються",
        q1=1.0,
        q2=1.0,
        qr=1.0,
        n_exits=150,
    )
    single(
        "Первинний брак 100 %, після доробки 0 %",
        "усі деталі доробляються і стають придатними",
        q1=1.0,
        q2=1.0,
        qr=0.0,
        n_exits=150,
    )
    single(
        "Доробка на В1 (R = 1)",
        "баланс зберігається, Q2 не містить доробок",
        rework_machine=1,
        n_exits=200,
    )
    order = priority_order_test()
    rows.append(
        {
            "case": "Q2 = [нова, доробка, нова]",
            "expected": "FIFO — нова 1; PRIORITY — доробка 2",
            "fifo_started": order["FIFO"]["started"],
            "priority_started": order["PRIORITY"]["started"],
        }
    )
    return rows


def assert_tests(rows: list[dict]) -> None:
    """Автоматична перевірка результатів тестів (помилка — AssertionError)."""
    r0, r1, r2, r3, r4 = rows
    assert r0["scrap"] == 0 and r0["reworked"] == 0 and r0["good"] == 150
    assert r1["scrap"] == 150 and r1["reworked"] == 150 and r1["good"] == 0
    assert r2["good"] == 150 and r2["reworked"] == 150 and r2["scrap"] == 0
    assert r3["arrivals"] == r3["good"] + r3["scrap"] + r3["unfinished"]
    # R = В2: доробки лише на В2; R = В1: на В2 немає жодної операції доробки.
    assert r1["rework_starts_b1"] == 0 and r1["rework_starts_b2"] >= 150
    assert r3["rework_starts_b2"] == 0 and r3["rework_starts_b1"] >= r3["reworked"] > 0
    assert r4["fifo_started"] == 1 and r4["priority_started"] == 2


# ---------------------------------------------------------------------------
# 5. Статистичні процедури факторного аналізу (підрозділ 3.2)
# ---------------------------------------------------------------------------


def cochran(variances: np.ndarray, m: int, alpha: float = 0.05) -> tuple[float, float]:
    """Критерій Кохрена: G = max s² / Σ s² та його критичне значення.

    Критичне значення G_кр = F / (F + k − 1), де F — квантиль розподілу Фішера
    рівня 1 − α/k зі ступенями вільності (m − 1) і (k − 1)(m − 1).
    """
    k = len(variances)
    g = float(variances.max() / variances.sum())
    f = stats.f.ppf(1 - alpha / k, m - 1, (k - 1) * (m - 1))
    return g, float(f / (f + k - 1))


def holm(pvalues: list[float]) -> list[float]:
    """Скориговані p-значення за методом Холма.

    p-значення впорядковуються за зростанням, i-те з них множиться на (k − i),
    а скориговані значення робляться монотонними і обмежуються одиницею.
    """
    order = np.argsort(pvalues)
    k = len(pvalues)
    adjusted = np.empty(k)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (k - rank) * pvalues[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist()


def factorial_analysis(
    X: np.ndarray, Y: np.ndarray, names: list[str], alpha: float = 0.05
) -> dict:
    """Повний факторний експеримент 2^k з m паралельними прогонами в кожній точці.

    X — кодовані рівні факторів (N × k), Y — відгуки прогонів (N × m).
    Послідовність: критерій Кохрена (3.6) → коефіцієнти (3.7) → критерій Стьюдента
    (3.8) → рівняння регресії → критерій Фішера (3.9)–(3.10).
    Якщо дисперсії неоднорідні, стандартна похибка коефіцієнта рахується як
    sqrt(Σ s_i² / m) / N, а число ступенів вільності — за Саттертвейтом.
    """
    N, m = Y.shape
    # Середні і дисперсії відгуку в точках плану, формула (3.5).
    ybar = Y.mean(axis=1)
    s2 = Y.var(axis=1, ddof=1)
    # Перевірка однорідності дисперсій за критерієм Кохрена (3.6).
    G, Gcr = cochran(s2, m, alpha)
    homogeneous = G < Gcr
    k = X.shape[1]
    # Розширена матриця плану: x0 і всі добутки факторів (взаємодії).
    columns, labels = [np.ones(N)], ["b0"]
    for order_ in range(1, k + 1):
        for combo in combinations(range(k), order_):
            columns.append(np.prod(X[:, combo], axis=1))
            labels.append("".join(names[c] for c in combo))
    F = np.column_stack(columns)
    # Коефіцієнти регресії b_j = Σ x_ij·ȳ_i / N, формула (3.7).
    b = F.T @ ybar / N
    d_rep = float(s2.mean())  # дисперсія відтворюваності
    # Похибка коефіцієнтів і ступені вільності для критерію Стьюдента (3.8).
    if homogeneous:
        se = math.sqrt(d_rep / (N * m))
        df = float(N * (m - 1))
    else:
        v = s2 / m
        se = math.sqrt(v.sum()) / N
        df = float(v.sum() ** 2 / np.sum(v**2 / (m - 1)))
    # Значущими вважаються коефіцієнти з |b_j| / s_b > t_кр.
    t_obs = np.abs(b) / se
    t_cr = float(stats.t.ppf(1 - alpha / 2, df))
    significant = (t_obs > t_cr).tolist()
    d = int(sum(significant))
    # Прогноз за рівнянням лише зі значущими коефіцієнтами, формула (3.9).
    y_hat = F[:, significant] @ b[significant]
    # Дисперсія адекватності і критерій Фішера, формула (3.10).
    d_ad = m * float(np.sum((ybar - y_hat) ** 2)) / (N - d) if N > d else float("nan")
    F_obs = d_ad / d_rep if N > d else float("nan")
    F_cr = float(stats.f.ppf(1 - alpha, N - d, N * (m - 1))) if N > d else float("nan")
    return {
        "ybar": ybar.tolist(),
        "s2": s2.tolist(),
        "cochran_G": G,
        "cochran_Gcr": Gcr,
        "homogeneous": bool(homogeneous),
        "labels": labels,
        "b": b.tolist(),
        "se_b": se,
        "df": df,
        "t_cr": t_cr,
        "t": t_obs.tolist(),
        "significant": significant,
        "d": d,
        "y_hat": y_hat.tolist(),
        "D_ad": d_ad,
        "D_rep": d_rep,
        "F": F_obs,
        "F_cr": F_cr,
        "adequate": bool(F_obs < F_cr) if N > d else None,
    }


def paired(base: list[Result], alt: list[Result], key: str = "mean_cycle_min") -> dict:
    """Парне порівняння за спільних випадкових чисел, формула (3.12).

    Різниці d_r = T_0r − T_1r обчислюються для прогонів з однаковими зернами;
    повертаються середня різниця з довірчим інтервалом, p-значення парного
    t-критерію і коефіцієнт кореляції пар (чим він вищий, тим точніше порівняння).
    """
    d = np.array([getattr(x, key) - getattr(y, key) for x, y in zip(base, alt)])
    c = ci(d)
    t = c["mean"] / (c["sd"] / math.sqrt(c["n"])) if c["sd"] > 0 else float("inf")
    c["p"] = float(2 * stats.t.sf(abs(t), c["n"] - 1))
    c["corr"] = float(
        np.corrcoef([getattr(x, key) for x in base], [getattr(y, key) for y in alt])[
            0, 1
        ]
    )
    return c


# ---------------------------------------------------------------------------
# 6. Експерименти розділів 2.4 і 3
# ---------------------------------------------------------------------------

# Вихідні змінні, для яких будуються довірчі інтервали (таблиці 2.3 і 3.1).
KEYS = (
    "mean_cycle_min",
    "utilization_b1",
    "utilization_b2",
    "mean_queue_b1",
    "mean_queue_b2",
    "mean_wait_b1_min",
    "mean_wait_b2_min",
    "mean_wip",
    "share_reworked",
    "share_scrap",
    "good_per_hour",
)

WARMUP = 100  # L — кількість виходів перехідного періоду (підрозділ 3.1)
BASE = Parameters(warmup_exits=WARMUP)  # базовий варіант з вилученням розгону


def summarize(results: list[Result]) -> dict:
    """Довірчі інтервали для всіх показників KEYS за серією прогонів."""
    return {k: ci([getattr(r, k) for r in results]) for k in KEYS}


def experiment_warmup(
    replications: int = 4000,
    length: int = 800,
    window: int = 25,
    tolerance: float = 0.02,
) -> dict:
    """Метод Велча (3.1): середні часи циклу j-ї деталі та їх ковзне середнє."""
    p = Parameters(n_exits=length, record_cycles=length, check_invariants=False)
    rows = []
    for r in range(replications):
        model = DiscreteEventModel(replace(p, seed=5000 + r))
        model.run()
        rows.append(model.cycles[:length])
    data = np.array(rows)
    # Середній за реалізаціями час циклу j-ї деталі і його ковзне середнє (3.1).
    yj = data.mean(axis=0)
    ma = np.convolve(yj, np.ones(window) / window, mode="valid")
    T_an = analytic(Parameters())["T"]
    # Кінець розгону: ковзне середнє далі не виходить зі смуги ±2 % від T.
    first_within = next(
        i for i in range(len(ma)) if np.all(np.abs(ma[i:] - T_an) / T_an < tolerance)
    )
    return {
        "yj": yj.tolist(),
        "ma": ma.tolist(),
        "window": window,
        "replications": replications,
        "T_analytic": T_an,
        "tolerance": tolerance,
        "transient_end": int(first_within + window // 2),
        "mean_first_50": float(yj[:50].mean()),
        "mean_after_L": float(yj[WARMUP:].mean()),
    }


def experiment_bias_check(runs: int = 100) -> dict:
    """Вплив вилучення перехідного періоду на оцінку часу циклу (N = 500)."""
    out = {}
    for L in (0, WARMUP):
        rs = run_series(Parameters(warmup_exits=L, check_invariants=False), runs, 2026)
        out[str(L)] = ci([r.mean_cycle_min for r in rs])
    long = run_series(
        Parameters(warmup_exits=WARMUP, n_exits=5000, check_invariants=False),
        runs,
        2026,
    )
    out["long_5000"] = ci([r.mean_cycle_min for r in long])
    return out


def experiment_base(runs: int = 100) -> dict:
    """Контрольний прогін, базова серія (N = 500) і довгі прогони (N = 5000).

    Результати використано в підрозділах 2.3, 2.4 і 3.1 (таблиці 2.3 і 3.1).
    """
    model = DiscreteEventModel(replace(BASE, trace_limit=20))
    control = model.run()
    series = run_series(BASE, runs, 2026)
    summ = summarize(series)
    T = summ["mean_cycle_min"]
    t = stats.t.ppf(0.975, runs - 1)
    # Необхідна кількість прогонів для точності 5 %, формула (3.3).
    m_min = math.ceil((t * T["sd"] / (0.05 * T["mean"])) ** 2)
    long_p = replace(BASE, n_exits=5000, check_invariants=False)
    long_fifo = run_series(long_p, runs, 2026)
    long_prio = run_series(replace(long_p, discipline="PRIORITY"), runs, 2026)
    prio_keys = (
        "mean_cycle_min",
        "mean_wait_b2_rework_min",
        "mean_wait_b2_primary_min",
        "mean_wait_b2_min",
    )
    return {
        "control": asdict(control),
        "trace": model.trace,
        "summary": summ,
        "analytic": analytic(Parameters()),
        "m_min_5pct": m_min,
        "long": summarize(long_fifo),
        "long_priority": {k: ci([getattr(r, k) for r in long_prio]) for k in prio_keys},
        "long_fifo_classes": {
            k: ci([getattr(r, k) for r in long_fifo]) for k in prio_keys
        },
        "analytic_priority": analytic(Parameters(discipline="PRIORITY")),
    }


def experiment_reaction(runs: int = 100) -> list[dict]:
    """Реакція вихідних змінних на зміну вхідних (таблиця 2.4), зерна 3026–3125."""
    cases = [
        ("Базовий варіант", {}),
        ("a = 40 хв", {"a": 40.0}),
        ("a = 60 хв", {"a": 60.0}),
        ("b2 = 50 хв", {"b2": 50.0}),
        ("b2 = 70 хв", {"b2": 70.0}),
        ("q1 = 0,05", {"q1": 0.05}),
        ("q1 = 0,20", {"q1": 0.20}),
    ]
    rows = []
    for label, kw in cases:
        p = replace(BASE, check_invariants=False, **kw)
        s = summarize(run_series(p, runs, 3026))
        rows.append({"case": label, "params": kw, "sim": s, "analytic": analytic(p)})
    return rows


# Рівні факторів плану 2^3 (таблиця 3.2): (нижній рівень, верхній рівень).
LEVELS = {"a": (47.0, 53.0), "p1": (0.65, 0.75), "q1": (0.07, 0.13)}


def factor_params(xa: float, xp: float, xq: float, n: int) -> Parameters:
    """Перехід від кодованих рівнів x ∈ {−1, 0, +1} до натуральних значень."""

    def nat(name: str, x: float) -> float:
        lo, hi = LEVELS[name]
        return round((lo + hi) / 2 + x * (hi - lo) / 2, 10)

    return replace(
        BASE,
        a=nat("a", xa),
        p1=nat("p1", xp),
        q1=nat("q1", xq),
        n_exits=n,
        check_invariants=False,
    )


def experiment_factorial(m: int = 40, n: int = 2000, seed0: int = 2_001_000) -> dict:
    """Повний факторний план 2^3 (a, p1, q1) для R = В2, FIFO, і центральна точка.

    Прогін r у кожній точці плану має зерно seed0 + r.
    """
    # Матриця плану в порядку Єйтса: x1 змінюється найчастіше (таблиця 3.3).
    X = np.array(list(product((-1, 1), repeat=3)), dtype=float)[:, ::-1]
    Y, points = [], []
    for row in X:
        p = factor_params(*row, n)
        rs = run_series(p, m, seed0)
        Y.append([r.mean_cycle_min for r in rs])
        an = analytic(p)
        points.append(
            {
                "a": p.a,
                "p1": p.p1,
                "q1": p.q1,
                "rho1": an["rho1"],
                "rho2": an["rho2"],
                "T_analytic": an["T"],
                "ci": ci(Y[-1]),
            }
        )
    Y = np.array(Y)
    res = factorial_analysis(X, Y, ["1", "2", "3"])
    # Центральна точка плану для перевірки кривизни, формула (3.11).
    pc = factor_params(0.0, 0.0, 0.0, n)
    yc = np.array([r.mean_cycle_min for r in run_series(pc, m, seed0)])
    diff = float(yc.mean() - res["b"][0])
    se = math.sqrt(yc.var(ddof=1) / m + res["D_rep"] / (len(X) * m))
    df = len(X) * (m - 1) + m - 1
    center = {
        "ci": ci(yc),
        "b0": res["b"][0],
        "diff": diff,
        "se": se,
        "t": abs(diff) / se,
        "t_cr": float(stats.t.ppf(0.975, df)),
        "T_analytic": analytic(pc)["T"],
    }
    return {
        "levels": LEVELS,
        "X": X.tolist(),
        "Y": Y.tolist(),
        "points": points,
        "analysis": res,
        "center": center,
        "m": m,
        "n": n,
        "seed0": seed0,
    }


def experiment_sweep(m: int = 40, n: int = 2000, seed0: int = 7_000_000) -> dict:
    """Залежність T(p1) для трьох варіантів управління за a = 50 і a = 45 хв.

    Частка p1 змінюється від 0,50 до 0,90 з кроком 0,05 (рисунок 3.2). Точки,
    де аналітичне завантаження перевищує 0,85, не моделюються (обмеження (1.8)).
    Усі точки мають спільні зерна seed0 + r, тому криві порівнянні між собою.
    """
    grid = [round(x, 2) for x in np.arange(0.50, 0.901, 0.05)]
    configs = {
        "В2, FIFO": dict(rework_machine=2, discipline="FIFO"),
        "В2, PRIORITY": dict(rework_machine=2, discipline="PRIORITY"),
        "В1, FIFO": dict(rework_machine=1, discipline="FIFO"),
    }
    out = {"grid": grid, "m": m, "n": n, "seed0": seed0, "curves": {}}
    for a in (50.0, 45.0):
        for name, kw in configs.items():
            pts = []
            for p1 in grid:
                p = replace(BASE, a=a, p1=p1, n_exits=n, check_invariants=False, **kw)
                an = analytic(p)
                # Пропуск режимів з завантаженням понад 0,85 за (1.7), (2.7).
                if not an["stable"] or max(an["rho1"], an["rho2"]) > 0.85:
                    pts.append(
                        {
                            "p1": p1,
                            "feasible": False,
                            "rho1": an["rho1"],
                            "rho2": an["rho2"],
                        }
                    )
                    continue
                c = ci([r.mean_cycle_min for r in run_series(p, m, seed0)])
                pts.append(
                    {
                        "p1": p1,
                        "feasible": True,
                        "ci": c,
                        "T_analytic": an.get("T"),
                        "rho1": an["rho1"],
                        "rho2": an["rho2"],
                    }
                )
            out["curves"][f"a={int(a)}|{name}"] = pts
    return out


def experiment_confirm(runs: int = 100, n: int = 2000, seed0: int = 8_000_000) -> dict:
    """Незалежна перевірка альтернатив проти базового варіанта (таблиця 3.5).

    Використовуються нові зерна (8 000 000 + r), що не брали участі у виборі
    альтернатив; p-значення чотирьох порівнянь у серії коригуються за Холмом.
    """
    out = {}
    for a in (50.0, 45.0):
        base_p = replace(BASE, a=a, n_exits=n, check_invariants=False)
        base = run_series(base_p, runs, seed0)
        alts = {
            "PRIORITY на В2": replace(base_p, discipline="PRIORITY"),
            "Доробка на В1, p1 = 0,60": replace(base_p, rework_machine=1, p1=0.60),
            "p1 = 0,75": replace(base_p, p1=0.75),
            "q1 = 0,05": replace(base_p, q1=0.05),
        }
        block = {
            "base": {
                "ci": ci([r.mean_cycle_min for r in base]),
                "rho1": float(np.mean([r.utilization_b1 for r in base])),
                "rho2": float(np.mean([r.utilization_b2 for r in base])),
                "w_rework": float(np.mean([r.mean_wait_b2_rework_min for r in base])),
                "w_primary": float(np.mean([r.mean_wait_b2_primary_min for r in base])),
            }
        }
        pvals = []
        for name, p in alts.items():
            rs = run_series(p, runs, seed0)
            comp = paired(base, rs)
            pvals.append(comp["p"])
            block[name] = {
                "ci": ci([r.mean_cycle_min for r in rs]),
                "diff": comp,
                "rho1": float(np.mean([r.utilization_b1 for r in rs])),
                "rho2": float(np.mean([r.utilization_b2 for r in rs])),
                "w_rework": float(np.mean([r.mean_wait_b2_rework_min for r in rs])),
                "w_primary": float(np.mean([r.mean_wait_b2_primary_min for r in rs])),
                "T_analytic": analytic(p).get("T"),
            }
        # Поправка Холма на множинні порівняння в межах одного навантаження.
        for (name, _), ph in zip(alts.items(), holm(pvals)):
            block[name]["diff"]["p_holm"] = ph
        out[f"a={int(a)}"] = block
    return out


def _json_default(obj):
    """Перетворення типів NumPy у звичайні типи Python для збереження в JSON."""
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Неможливо серіалізувати {type(obj)}")


def run_all(out_dir: str) -> dict:
    """Запуск усіх експериментів розділів 2.4 і 3 та збереження results.json.

    Перед експериментами автоматично виконуються верифікаційні тести.
    """
    path = Path(out_dir)
    path.mkdir(parents=True, exist_ok=True)
    tests = verification_tests()
    assert_tests(tests)
    results = {
        "verification": tests,
        "base": experiment_base(),
        "reaction": experiment_reaction(),
        "warmup": experiment_warmup(),
        "bias": experiment_bias_check(),
        "factorial": experiment_factorial(),
        "sweep": experiment_sweep(),
        "confirm": experiment_confirm(),
    }
    (path / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=1, default=_json_default),
        encoding="utf-8",
    )
    return results


# ---------------------------------------------------------------------------
# 7. Інтерфейс командного рядка
# ---------------------------------------------------------------------------


def main() -> None:
    """Точка входу: підкоманди run (прогін або серія), test (тести), experiments."""
    parser = argparse.ArgumentParser(
        description="Імітаційна модель ділянки з одноразовою доробкою"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    # Підкоманда run: параметри відповідають таблиці 1.1, L і N — підрозділу 3.1.
    run = sub.add_parser("run", help="один прогін або серія прогонів")
    run.add_argument("--runs", type=int, default=1)
    run.add_argument("--seed", type=int, default=2026)
    run.add_argument("--n-exits", type=int, default=500)
    run.add_argument("--warmup", type=int, default=WARMUP)
    run.add_argument("--a", type=float, default=50.0)
    run.add_argument("--p1", type=float, default=0.70)
    run.add_argument("--b1", type=float, default=40.0)
    run.add_argument("--b2", type=float, default=60.0)
    run.add_argument("--q1", type=float, default=0.10)
    run.add_argument("--q2", type=float, default=0.15)
    run.add_argument("--qr", type=float, default=0.15)
    run.add_argument("--discipline", choices=("FIFO", "PRIORITY"), default="FIFO")
    run.add_argument("--rework-machine", type=int, choices=(1, 2), default=2)
    run.add_argument("--trace", type=int, default=0)
    run.add_argument("--json", action="store_true")
    sub.add_parser("test", help="верифікаційні тести")
    exp = sub.add_parser("experiments", help="усі експерименти розділів 2.4 і 3")
    exp.add_argument("--out", default="results")
    args = parser.parse_args()

    # Виконання обраної підкоманди.
    if args.command == "test":
        rows = verification_tests()
        assert_tests(rows)
        print(json.dumps(rows, ensure_ascii=False, indent=1, default=_json_default))
        print("Усі верифікаційні тести пройдено")
        return
    if args.command == "experiments":
        run_all(args.out)
        print(f"Результати збережено в {args.out}/results.json")
        return

    p = Parameters(
        a=args.a,
        p1=args.p1,
        b1=args.b1,
        b2=args.b2,
        q1=args.q1,
        q2=args.q2,
        qr=args.qr,
        n_exits=args.n_exits,
        warmup_exits=args.warmup,
        discipline=args.discipline,
        rework_machine=args.rework_machine,
        seed=args.seed,
        trace_limit=args.trace,
    )
    an = analytic(p)
    if args.runs == 1:
        model = DiscreteEventModel(p)
        result = model.run()
        if args.json:
            print(
                json.dumps(
                    {"result": asdict(result), "trace": model.trace},
                    ensure_ascii=False,
                    indent=1,
                    default=_json_default,
                )
            )
            return
        for row in model.trace:
            print(
                f"t={row['t']:10.3f}  {row['event']:7s} {row['machine']:2s}  "
                f"{row['action']:45s} Q1={row['Q1']} Q2={row['Q2']} "
                f"B1={row['B1']} B2={row['B2']} виходи={row['exits']}"
            )
        for k, v in asdict(result).items():
            print(f"{k:26s}: {v:12.5f}" if isinstance(v, float) else f"{k:26s}: {v}")
    else:
        summ = summarize(run_series(p, args.runs))
        if args.json:
            print(
                json.dumps(
                    {"summary": summ, "analytic": an},
                    ensure_ascii=False,
                    indent=1,
                    default=_json_default,
                )
            )
            return
        print(
            f"Прогонів: {args.runs}; L = {p.warmup_exits}; N = {p.n_exits}; "
            f"зерна {p.seed}–{p.seed + args.runs - 1}"
        )
        for k, c in summ.items():
            print(
                f"{k:22s}: {c['mean']:10.4f} ± {c['half']:8.4f}  "
                f"(ε = {c['eps_pct']:5.2f} %)"
            )
    if an["stable"]:
        print(
            f"Аналітика: ρ1 = {an['rho1']:.4f}, ρ2 = {an['rho2']:.4f}, "
            f"T = {an['T']:.2f} хв"
        )
    else:
        print("Аналітика: режим нестаціонарний (ρ ≥ 1)")


if __name__ == "__main__":
    main()
