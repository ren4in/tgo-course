# ============================================================================
# Файл: run.py
# Создан: 19.11.2026
# Автор: Измайлов С.В.
# Проект: Технологии глубокого обучения и нейронных сетей, работа pt02
# Описание: Вторая лабораторная: BPE, собственный decoder-only Transformer,
#           обучение, генерация, сравнение с биграммами и отчёт.
# ============================================================================
"""Обучить собственный трансформер, оценить качество и сохранить отчёт."""

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import re
import time
from urllib.request import urlopen

import torch
from torch import nn
from torch.nn import functional as F


# Путь к файлам определяется расположением скрипта, а не текущей папкой консоли.
HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
CORPUS = HERE.parent / "pt01" / "corpus.txt"
BPE_FILE = HERE.parent / "pt01" / "artifacts" / "bpe.json"
CORPUS_URL = (
    "https://raw.githubusercontent.com/nevmenandr/word2vec-russian-novels/"
    "master/books_before/WarAndPeace.txt"
)
WORD_PATTERN = re.compile(r"[а-я]+(?:-[а-я]+)*")
END_OF_WORD = "</w>"


def load_words() -> tuple[list[str], list[str]]:
    """Загрузить роман, нормализовать слова и разделить их в отношении 90/10.

    Returns:
        Обучающие слова и последние десять процентов проверочных слов.
    """
    if not CORPUS.exists():
        # Если после первой работы корпус удалён, скачиваем его повторно.
        CORPUS.parent.mkdir(parents=True, exist_ok=True)
        print("Скачивание корпуса «Война и мир»...")
        with urlopen(CORPUS_URL, timeout=60) as response:
            CORPUS.write_bytes(response.read())

    source = CORPUS.read_text(encoding="utf-8-sig")
    normalized = source.lower().replace("ё", "е")
    words = WORD_PATTERN.findall(normalized)
    border = int(0.9 * len(words))

    # Порядок слов сохраняем: проверка должна быть на конце романа,
    # а не на случайных словах, которые могли встретиться в обучении.
    return words[:border], words[border:]


class BPETokenizer:
    """Применять готовые слияния BPE из первой работы по их порядку."""

    def __init__(self, bpe_file: Path, words: list[str]) -> None:
        """Восстановить список слияний, их ранги и номера токенов.

        Args:
            bpe_file: JSON с обученными в первой работе слияниями.
            words: Слова корпуса для определения исходного алфавита.
        """
        report = json.loads(bpe_file.read_text(encoding="utf-8"))
        self.merges: list[tuple[str, str]] = [
            (left, right) for left, right in report["merges"]
        ]
        self.ranks = {pair: index for index, pair in enumerate(self.merges)}

        # Словарь нужен нейросети: она работает с целыми числами, не со строками.
        # Сначала символы и маркер конца слова, затем результаты всех слияний.
        alphabet = sorted(set("".join(words)))
        self.id_to_token = alphabet + [END_OF_WORD] + [
            left + right for left, right in self.merges
        ]
        if len(self.id_to_token) != len(set(self.id_to_token)):
            raise ValueError("В словаре BPE обнаружены повторяющиеся токены")
        self.token_to_id = {
            token: index for index, token in enumerate(self.id_to_token)
        }
        self.cache: dict[str, list[int]] = {}

    def encode_word(self, word: str) -> list[int]:
        """Превратить слово в номера BPE-токенов, учитывая ранги слияний.

        Args:
            word: Нормализованное русское слово.

        Returns:
            Номера токенов в исходном порядке, включая конец слова.
        """
        if word in self.cache:
            return self.cache[word]

        pieces = list(word) + [END_OF_WORD]
        while len(pieces) > 1:
            # Из доступных соседних пар сначала сливается самая ранняя
            # в обученном списке BPE, а не самая длинная строка.
            choices = [
                (self.ranks[(left, right)], index)
                for index, (left, right) in enumerate(zip(pieces, pieces[1:]))
                if (left, right) in self.ranks
            ]
            if not choices:
                break
            _, index = min(choices)
            pieces[index:index + 2] = [pieces[index] + pieces[index + 1]]

        ids = [self.token_to_id[piece] for piece in pieces]
        self.cache[word] = ids
        return ids

    def encode_words(self, words: list[str]) -> list[int]:
        """Объединить слова в единый поток номеров токенов для модели."""
        return [token_id for word in words for token_id in self.encode_word(word)]

    def decode(self, ids: list[int]) -> str:
        """Собрать текст обратно, заменив маркеры конца слова пробелами."""
        pieces = (self.id_to_token[index] for index in ids)
        return "".join(pieces).replace(END_OF_WORD, " ").strip()


def inspect_data(bpe_file: Path) -> None:
    """Показать результат первого этапа, не запуская обучение модели."""
    train_words, val_words = load_words()
    tokenizer = BPETokenizer(bpe_file, train_words + val_words)
    train_ids = tokenizer.encode_words(train_words)
    val_ids = tokenizer.encode_words(val_words)
    example = train_words[:5]
    example_ids = tokenizer.encode_words(example)

    print(f"Обучающих слов: {len(train_words)}")
    print(f"Проверочных слов: {len(val_words)}")
    print(f"Слияний BPE: {len(tokenizer.merges)}")
    print(f"Размер словаря токенов: {len(tokenizer.id_to_token)}")
    print(f"Токенов для обучения: {len(train_ids)}")
    print(f"Токенов для проверки: {len(val_ids)}")
    print(f"Пример слов: {' '.join(example)}")
    print(f"Номера токенов: {example_ids}")
    print(f"Обратная сборка: {tokenizer.decode(example_ids)}")



class CausalSelfAttention(nn.Module):
    """Считать многоголовое внимание без просмотра будущих токенов."""

    def __init__(self, d_model: int, n_heads: int, context: int) -> None:
        """Создать три обучаемые проекции Q/K/V и объединение голов.

        Args:
            d_model: Размер вектора каждого токена.
            n_heads: Число независимых голов внимания.
            context: Максимальная длина окна, для которого строится маска.
        """
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model должен делиться на n_heads")

        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)
        self.output = nn.Linear(d_model, d_model)

        # Нижний треугольник разрешает позиции видеть себя и всё слева.
        # register_buffer сохраняет маску вместе с моделью, но не обучает её.
        mask = torch.tril(torch.ones(context, context, dtype=torch.bool))
        self.register_buffer("causal_mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Вернуть контекстные представления размерности (batch, time, d_model)."""
        batch, time, d_model = x.shape

        # Каждую из трёх проекций делим на независимые головы.
        # (B, T, C) -> (B, H, T, C/H).
        def split_heads(values: torch.Tensor) -> torch.Tensor:
            return values.reshape(batch, time, self.n_heads, self.head_dim).transpose(1, 2)

        q = split_heads(self.query(x))
        k = split_heads(self.key(x))
        v = split_heads(self.value(x))

        # Оценка сходства между каждым запросом и ключом.
        # Масштабирование предотвращает слишком резкий softmax.
        scores = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)

        # Все ячейки выше диагонали исключены ДО softmax.
        # В будущем будет лежать правильный следующий токен; подглядывать нельзя.
        scores = scores.masked_fill(~self.causal_mask[:time, :time], float("-inf"))
        weights = F.softmax(scores, dim=-1)

        # Усредняем векторы V с вычисленными весами, затем соединяем головы.
        attended = weights @ v
        attended = attended.transpose(1, 2).contiguous().reshape(batch, time, d_model)
        return self.output(attended)


class TransformerBlock(nn.Module):
    """Один слой декодера: внимание и MLP с нормализацией и остатками."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, context: int) -> None:
        """Собрать обе части слоя и два блока нормализации."""
        super().__init__()
        self.attention_norm = nn.LayerNorm(d_model)
        self.attention = CausalSelfAttention(d_model, n_heads, context)
        self.feedforward_norm = nn.LayerNorm(d_model)
        self.feedforward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Пропустить представления через внимание, затем полносвязную сеть."""
        # Остаточные связи сохраняют исходный сигнал и облегчают обучение.
        x = x + self.attention(self.attention_norm(x))
        x = x + self.feedforward(self.feedforward_norm(x))
        return x


class TinyTransformer(nn.Module):
    """Небольшой decoder-only Transformer для предсказания следующего BPE-токена."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_layers: int = 4,
        n_heads: int = 4,
        d_ff: int = 512,
        context: int = 128,
    ) -> None:
        """Собрать модель с параметрами, рекомендованными в лабораторной."""
        super().__init__()
        self.context = context
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(context, d_model)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, context)
            for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Для каждого входного токена вернуть оценки всех токенов словаря.

        Args:
            token_ids: Индексы BPE-токенов формы (batch, time).

        Returns:
            Логиты формы (batch, time, vocab_size), пока не вероятности.
        """
        batch, time = token_ids.shape
        if time > self.context:
            raise ValueError(f"Длина {time} превышает контекст {self.context}")

        positions = torch.arange(time, device=token_ids.device)
        x = self.token_embedding(token_ids) + self.position_embedding(positions)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.final_norm(x))


def inspect_model(bpe_file: Path) -> None:
    """Создать НЕобученную модель и проверить размеры и причинную маску."""
    torch.manual_seed(42)
    train_words, val_words = load_words()
    tokenizer = BPETokenizer(bpe_file, train_words + val_words)
    model = TinyTransformer(vocab_size=len(tokenizer.id_to_token)).eval()

    # Берём небольшой реальный фрагмент текста из первого этапа.
    example_ids = tokenizer.encode_words(train_words[:8])[:12]
    token_ids = torch.tensor([example_ids], dtype=torch.long)
    with torch.inference_mode():
        logits = model(token_ids)

        # Меняем ПОСЛЕДНИЙ токен и смотрим, изменились ли ответы раньше него.
        # Если маска корректна, будущий токен не влияет на предыдущие позиции.
        changed_ids = token_ids.clone()
        changed_ids[0, -1] = (changed_ids[0, -1] + 1) % len(tokenizer.id_to_token)
        changed_logits = model(changed_ids)
        causal_ok = torch.allclose(
            logits[:, :-1], changed_logits[:, :-1], atol=1e-6, rtol=1e-5,
        )
    if not causal_ok:
        raise AssertionError("Маска не предотвращает просмотр будущего")

    n_params = sum(parameter.numel() for parameter in model.parameters())
    print("Архитектура: decoder-only Transformer")
    print(f"Размер словаря: {len(tokenizer.id_to_token)}")
    print("Ширина: 128; слоёв: 4; голов: 4; контекст: 128")
    print(f"Обучаемых параметров: {n_params}")
    print(f"Форма входа: {tuple(token_ids.shape)}")
    print(f"Форма выхода (логиты): {tuple(logits.shape)}")
    print("Проверка причинной маски: ПРОЙДЕНА")
    print("Модель пока не обучена: её прогнозы случайны.")


class TextGenerator:
    """Генерировать текст обученным трансформером с исходным BPE-словарём."""

    def __init__(self, model: TinyTransformer, tokenizer: BPETokenizer) -> None:
        """Сохранить модель и токенизатор для последовательной генерации.

        Args:
            model: Наша модель, обученная на BPE-токенах.
            tokenizer: Те же слияния и номера токенов, что при обучении.
        """
        self.model = model
        self.tokenizer = tokenizer

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_p: float | None = None,
    ) -> tuple[str, list[int]]:
        """Продолжить затравку и вернуть текст и номера ТОЛЬКО новых токенов.

        Args:
            prompt: Начальные слова для модели, например «князь андрей».
            max_new_tokens: Сколько новых BPE-токенов нужно выбрать.
            temperature: Температура распределения; ноль — жадный выбор.
            top_p: Порог накопленной вероятности для nucleus sampling.

        Returns:
            Полный текст с затравкой и список добавленных идентификаторов.
        """
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens должен быть неотрицательным")
        if temperature < 0:
            raise ValueError("temperature не может быть отрицательной")
        if top_p is not None and not (0 < top_p <= 1):
            raise ValueError("top_p должен лежать в интервале (0, 1]")

        # Повторяем нормализацию из первой работы: «ё» -> «е», без пунктуации.
        words = WORD_PATTERN.findall(prompt.lower().replace("ё", "е"))
        if not words:
            raise ValueError("В затравке нет русских слов")
        prompt_ids = self.tokenizer.encode_words(words)
        sequence = list(prompt_ids)
        generated: list[int] = []
        device = next(self.model.parameters()).device

        # В режиме генерации dropout и накопление градиентов не нужны.
        self.model.eval()
        for _ in range(max_new_tokens):
            # Контекст ограничен 128 токенами: длинный префикс обрезаем слева.
            context_ids = sequence[-self.model.context:]
            inputs = torch.tensor([context_ids], dtype=torch.long, device=device)
            logits = self.model(inputs)[0, -1, :]

            if temperature == 0:
                # Жадный режим всегда выбирает самый вероятный следующий токен.
                chosen = int(torch.argmax(logits).item())
            else:
                # Чем выше температура, тем более плоское распределение.
                scaled = logits / temperature
                if top_p is not None:
                    # Сортируем токены по вероятности и оставляем минимальный
                    # префикс, чья суммарная вероятность достигает порога p.
                    sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
                    sorted_probs = F.softmax(sorted_logits, dim=-1)
                    previous_mass = torch.cumsum(sorted_probs, dim=-1) - sorted_probs
                    sorted_logits = sorted_logits.masked_fill(
                        previous_mass >= top_p, float("-inf"),
                    )
                    filtered_logits = torch.full_like(scaled, float("-inf"))
                    filtered_logits.scatter_(0, sorted_indices, sorted_logits)
                    scaled = filtered_logits

                probabilities = F.softmax(scaled, dim=-1)
                chosen = int(torch.multinomial(probabilities, num_samples=1).item())

            sequence.append(chosen)
            generated.append(chosen)

        # Маркер </w> преобразуется в пробел, как в первой лабораторной.
        return self.tokenizer.decode(sequence), generated


def find_greedy_loop(ids: list[int], width: int = 4) -> int | None:
    """Найти начало ПЕРВОЙ повторившейся четверки среди новых токенов.

    Args:
        ids: Только токены, сгенерированные после затравки.
        width: Длина совпадающего фрагмента (в задании четыре токена).

    Returns:
        Индекс начала повторного появления, либо None, если цикла нет.
    """
    seen: set[tuple[int, ...]] = set()
    for start in range(len(ids) - width + 1):
        fragment = tuple(ids[start:start + width])
        if fragment in seen:
            return start
        seen.add(fragment)
    return None


def save_generation(model: TinyTransformer, tokenizer: BPETokenizer, fast: bool) -> None:
    """Записать четыре режима генерации в generation.json.

    Args:
        model: Уже обученная модель, не новая случайная инициализация.
        tokenizer: Токенизатор первой лабораторной.
        fast: Ограничить длину продолжения до 40 токенов вместо 80.
    """
    prompt = "князь андрей"
    n_tokens = 40 if fast else 80
    generator = TextGenerator(model, tokenizer)
    modes = [
        ("greedy", 0.0, None),
        ("t0.7", 0.7, None),
        ("t1.5", 1.5, None),
        ("top_p0.9", 1.0, 0.9),
    ]
    runs = []
    for name, temperature, top_p in modes:
        text, ids = generator.generate(
            prompt, n_tokens, temperature=temperature, top_p=top_p,
        )
        record = {
            "name": name,
            "temperature": temperature,
            "top_p": top_p,
            "text": text,
            "ids": ids,
            "n_tokens": len(ids),
        }
        if name == "greedy":
            record["loop_start"] = find_greedy_loop(ids)
        runs.append(record)
        print(f"Режим {name}: {text[:180]}...", flush=True)

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS / "generation.json").write_text(
        json.dumps({
            "model": "tiny", "prompt": prompt,
            "max_new_tokens": n_tokens, "runs": runs,
        }, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("Сохранён файл generation.json", flush=True)

# Конфигурация не меняется между этапами, чтобы результаты можно было сравнить.
MODEL_WIDTH = 128
MODEL_LAYERS = 4
MODEL_HEADS = 4
MODEL_FF = 512
CONTEXT = 128
LEARNING_RATE = 1e-3
SEED = 42
VALIDATION_WINDOWS = 20


def sample_windows(
    stream: torch.Tensor,
    count: int,
    context: int,
    generator: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Взять случайные окна из ОДНОГО раздела корпуса, не смешивая выборки.

    Args:
        stream: Одномерный поток целочисленных ID токенов.
        count: Число окон в батче.
        context: Число входных токенов; ещё один нужен для правильных ответов.
        generator: Собственный генератор случайных позиций для повторяемости.
        device: CPU или CUDA, где выполняется модель.

    Returns:
        Тензор размера (count, context + 1): токены и сдвинутые ответы.
    """
    if stream.numel() <= context:
        raise ValueError("Для выборки окон токенов меньше, чем длина контекста")

    # Последняя позиция каждого окна — правильный токен после входного контекста.
    starts = torch.randint(
        low=0, high=stream.numel() - context,
        size=(count,), generator=generator,
    )
    positions = starts[:, None] + torch.arange(context + 1)
    return stream[positions].to(device)


def next_token_loss(model: TinyTransformer, windows: torch.Tensor) -> torch.Tensor:
    """Посчитать кросс-энтропию по всем позициям, предсказывая токен справа.

    Args:
        model: Наш трансформер со случайными или уже обновлёнными весами.
        windows: Батч последовательностей длиной context + 1.

    Returns:
        Среднюю отрицательную логарифмическую вероятность верного токена.
    """
    # Из [A, B, C, D] модель получает [A, B, C], а угадывает [B, C, D].
    inputs = windows[:, :-1]
    answers = windows[:, 1:]
    logits = model(inputs)
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)), answers.reshape(-1),
    )


def evaluate_windows(model: TinyTransformer, windows: torch.Tensor) -> float:
    """Оценить лосс без градиентов и не изменяя параметры модели."""
    model.eval()
    with torch.inference_mode():
        value = next_token_loss(model, windows).item()
    model.train()
    return value


def train_model(
    bpe_file: Path, fast: bool, record_samples: bool = False,
) -> tuple[TinyTransformer, BPETokenizer, list[str], list[str]]:
    """Обучить трансформер и сохранить параметры запуска и кривую потерь.

    Args:
        bpe_file: Результат токенизации первой лабораторной.
        fast: 200 шагов по 16 окон вместо 2000 шагов по 32 окна.
        record_samples: Сохранить образцы на разных стадиях обучения.

    Returns:
        Обученная модель, токенизатор, обучающие и отложенные слова.
        Они понадобятся в следующих этапах для генерации и сравнения моделей.
    """
    # Ограничиваем количество CPU-потоков для предсказуемой скорости на ноутбуке.
    # Заодно фиксируем случайную инициализацию весов PyTorch.
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_words, val_words = load_words()
    tokenizer = BPETokenizer(bpe_file, train_words + val_words)
    train_ids = torch.tensor(tokenizer.encode_words(train_words), dtype=torch.long)
    val_ids = torch.tensor(tokenizer.encode_words(val_words), dtype=torch.long)

    model = TinyTransformer(
        vocab_size=len(tokenizer.id_to_token),
        d_model=MODEL_WIDTH,
        n_layers=MODEL_LAYERS,
        n_heads=MODEL_HEADS,
        d_ff=MODEL_FF,
        context=CONTEXT,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    steps = 200 if fast else 2000
    batch_size = 16 if fast else 32
    interval = 25 if fast else 100

    # Один и тот же prompt нужен, чтобы сравнить качество продолжения на шагах.
    # Генерация использует ту же модель и веса, что текущий шаг обучения.
    generator = TextGenerator(model, tokenizer) if record_samples else None
    sample_steps = {0, 50, 100, steps} if fast else {0, 100, 500, steps}
    sample_rows: list[dict] = []

    def capture_sample(step: int) -> None:
        """Сохранить продолжение затравки, не влияя на градиенты обучения."""
        if generator is None or step not in sample_steps:
            return
        text, _ = generator.generate("князь андрей", 60, temperature=0.8)
        sample_rows.append({"step": step, "text": text})
        print(f"Образец на шаге {step}: {text[:160]}...", flush=True)

    # Отложенные позиции выбираем один раз — иначе val_loss будет прыгать
    # не только из-за обучения, но и из-за смены проверочных фрагментов.
    validation_rng = torch.Generator().manual_seed(SEED + 1)
    baseline_rng = torch.Generator().manual_seed(SEED + 2)
    training_rng = torch.Generator().manual_seed(SEED + 3)
    val_windows = sample_windows(
        val_ids, VALIDATION_WINDOWS, CONTEXT, validation_rng, device,
    )
    initial_train_windows = sample_windows(
        train_ids, VALIDATION_WINDOWS, CONTEXT, baseline_rng, device,
    )

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    curve_file = ARTIFACTS / "train_curve.csv"
    print(
        f"Обучение на {device}: {steps} шагов, батч {batch_size}, "
        f"контекст {CONTEXT}; параметров {sum(p.numel() for p in model.parameters())}",
        flush=True,
    )
    started = time.perf_counter()

    # Записываем CSV постепенно: можно следить за результатом до завершения.
    with curve_file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "train_loss", "val_loss"])

        # Шаг 0 — чистая случайная модель, ДО первого обновления AdamW.
        initial_train = evaluate_windows(model, initial_train_windows)
        initial_val = evaluate_windows(model, val_windows)
        writer.writerow([0, f"{initial_train:.6f}", f"{initial_val:.6f}"])
        stream.flush()
        print(f"Шаг    0: train_loss={initial_train:.4f}, val_loss={initial_val:.4f}", flush=True)
        capture_sample(0)

        losses_since_report: list[float] = []
        for step in range(1, steps + 1):
            # Окна берём ТОЛЬКО из 90% обучающей части; валидацию не трогаем.
            batch = sample_windows(train_ids, batch_size, CONTEXT, training_rng, device)

            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss = next_token_loss(model, batch)
            loss.backward()
            # Ограничение градиента предотвращает редкие слишком большие скачки.
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            losses_since_report.append(loss.item())

            if step % interval == 0:
                # Обучающий loss — среднее по реальным обновлениям с прошлого отчёта.
                train_loss = sum(losses_since_report) / len(losses_since_report)
                val_loss = evaluate_windows(model, val_windows)
                writer.writerow([step, f"{train_loss:.6f}", f"{val_loss:.6f}"])
                stream.flush()
                print(
                    f"Шаг {step:4d}: train_loss={train_loss:.4f}, "
                    f"val_loss={val_loss:.4f}", flush=True,
                )
                losses_since_report.clear()

            # Образцы на промежуточных шагах, не только в конце обучения.
            capture_sample(step)

    if record_samples:
        (ARTIFACTS / "samples.json").write_text(
            json.dumps({
                "prompt": "князь андрей", "temperature": 0.8,
                "samples": sample_rows,
            }, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print("Сохранён файл samples.json", flush=True)

    elapsed_minutes = (time.perf_counter() - started) / 60
    config = {
        "vocab_size": len(tokenizer.id_to_token),
        "d_model": MODEL_WIDTH,
        "n_layers": MODEL_LAYERS,
        "n_heads": MODEL_HEADS,
        "d_ff": MODEL_FF,
        "context": CONTEXT,
        "n_params": sum(parameter.numel() for parameter in model.parameters()),
        "steps": steps,
        "batch": batch_size,
        "lr": LEARNING_RATE,
        "seed": SEED,
        "train_tokens": train_ids.numel(),
        "val_tokens": val_ids.numel(),
        "bpe_merges": len(tokenizer.merges),
        "train_minutes": round(elapsed_minutes, 3),
        "device": str(device),
    }
    (ARTIFACTS / "tiny_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(f"Завершено за {elapsed_minutes:.2f} мин. Результаты: {ARTIFACTS}")
    return model, tokenizer, train_words, val_words



class BigramEvaluator:
    """Оценивать вероятность следующего слова по счётчикам из первой работы.

    В отличие от трансформера, биграммы работают с целыми словами. Сглаживание
    alpha=0.01 и формула вероятности совпадают с BigramModel из pt01/run.py.
    """

    def __init__(self, train_words: list[str], alpha: float = 0.01) -> None:
        """Подсчитать частоты соседних слов только в обучающей части.

        Args:
            train_words: Исходный упорядоченный поток обучающих слов.
            alpha: Положительная добавка для ранее не встречавшихся переходов.
        """
        if alpha <= 0:
            raise ValueError("Сглаживание должно быть положительным")
        self.alpha = alpha
        self.vocab_size = len(set(train_words))
        self.context_counts = Counter(train_words[:-1])
        self.pair_counts: dict[str, Counter[str]] = defaultdict(Counter)
        for previous, following in zip(train_words, train_words[1:]):
            self.pair_counts[previous][following] += 1

    def evaluate(self, words: list[str]) -> tuple[int, float]:
        """Вернуть число проверенных переходов и сумму -ln P(слово | предыдущее).

        Первое слово проверочного отрывка выступает контекстом, поэтому
        считаются переходы начиная со второго слова, как в pt01.
        """
        nats = 0.0
        for previous, current in zip(words, words[1:]):
            pair_count = self.pair_counts.get(previous, {}).get(current, 0)
            denominator = self.context_counts[previous] + self.alpha * self.vocab_size
            probability = (pair_count + self.alpha) / denominator
            nats -= math.log(probability)
        return len(words) - 1, nats


@torch.inference_mode()
def evaluate_transformer_tokens(
    model: TinyTransformer, tokens: list[int], prefix_tokens: int,
) -> tuple[int, float]:
    """Суммировать -ln P(правильный BPE-токен) на проверочном отрывке.

    Для экономии памяти последовательность идёт окнами из 128 токенов.
    Первые токены каждого окна дают контекст следующим: один и тот же токен
    никогда не оценивается дважды. Первое целое СЛОВО служит контекстом:
    его BPE-токены не оцениваются, как и в биграммном сравнении.

    Args:
        model: Обученный трансформер, весов не изменяем.
        tokens: BPE-поток первых 300 или 2000 проверочных слов.
        prefix_tokens: Длина первого слова в токенах — не входит в оценку.

    Returns:
        Число предсказанных токенов и суммарный отрицательный логарифм.
    """
    model.eval()
    device = next(model.parameters()).device
    nats_total = 0.0
    predicted_tokens = 0

    for start in range(0, len(tokens) - 1, model.context):
        # Вход длиной T отвечает за следующие T токенов.
        # Граничный токен следующего окна повторяется лишь как КОНТЕКСТ.
        segment = tokens[start:start + model.context + 1]
        if len(segment) <= 1:
            continue
        input_ids = torch.tensor([segment[:-1]], dtype=torch.long, device=device)
        expected = torch.tensor(segment[1:], dtype=torch.long, device=device)
        predictions = model(input_ids)[0]
        # Целевая позиция в исходном потоке = start + 1 + индекс в expected.
        # Пропускаем ВСЕ подслова первого проверочного слова, не только его
        # первый BPE-токен: обе модели оценивают одни и те же целые слова.
        skipped = max(0, prefix_tokens - (start + 1))
        if skipped >= len(expected):
            continue
        nats_total += float(F.cross_entropy(
            predictions[skipped:], expected[skipped:], reduction="sum",
        ).item())
        predicted_tokens += len(expected) - skipped

    if predicted_tokens != len(tokens) - prefix_tokens:
        raise AssertionError("При оценке трансформера пропущены проверочные токены")
    return predicted_tokens, nats_total


def score_record(tokens: int, nats_total: float, words: int) -> dict:
    """Перевести суммарный loss к натам и перплексии на одно слово."""
    nats_per_word = nats_total / words
    return {
        "tokens": tokens,
        "nats_total": nats_total,
        "nats_per_word": nats_per_word,
        "ppl_per_word": math.exp(nats_per_word),
    }


def save_evaluation(
    model: TinyTransformer, tokenizer: BPETokenizer,
    train_words: list[str], val_words: list[str], fast: bool,
) -> dict:
    """Сравнить обе модели на одних первых 300/2000 проверочных словах.

    Важно: каждая модель считает loss в СВОИХ единицах (слова или BPE),
    а нормировка у обеих общая: число слов выбранного отрывка.
    Благодаря этому нельзя ошибочно сравнить loss «на BPE-токен» с loss
    «на слово» напрямую: количество BPE-токенов на слово неодинаково.
    """
    words = val_words[:300 if fast else 2000]
    if len(words) < 300:
        raise ValueError("Для сравнения нужно хотя бы 300 проверочных слов")

    baseline = BigramEvaluator(train_words, alpha=0.01)
    bigram_count, bigram_nats = baseline.evaluate(words)
    bpe_tokens = tokenizer.encode_words(words)
    first_word_tokens = len(tokenizer.encode_word(words[0]))
    tiny_count, tiny_nats = evaluate_transformer_tokens(
        model, bpe_tokens, prefix_tokens=first_word_tokens,
    )

    report = {
        "words": len(words),
        "bigram": {
            **score_record(bigram_count, bigram_nats, len(words)),
            "alpha": baseline.alpha,
        },
        "tiny": score_record(tiny_count, tiny_nats, len(words)),
    }
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS / "eval.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(
        f"Сравнение на {len(words)} словах: "
        f"bigram={report['bigram']['nats_per_word']:.3f}, "
        f"tiny={report['tiny']['nats_per_word']:.3f} нат/слово",
        flush=True,
    )
    print("Сохранён файл eval.json", flush=True)
    return report


def write_readme() -> None:
    """Сформировать итоговые три раздела README из реальных артефактов.

    README перезаписывается после КАЖДОГО полноценного или быстрого прогона,
    чтобы таблицы и выводы соответствовали конкретным весам и результатам,
    а не заранее придуманным числам. Бонусы намеренно не включены.
    """
    config = json.loads((ARTIFACTS / "tiny_config.json").read_text(encoding="utf-8"))
    samples = json.loads((ARTIFACTS / "samples.json").read_text(encoding="utf-8"))
    generation = json.loads((ARTIFACTS / "generation.json").read_text(encoding="utf-8"))
    evaluation = json.loads((ARTIFACTS / "eval.json").read_text(encoding="utf-8"))
    with (ARTIFACTS / "train_curve.csv").open(encoding="utf-8", newline="") as fh:
        curve = list(csv.DictReader(fh))

    mode = "быстрого" if config["steps"] == 200 else "полного"
    winner = "трансформер" if (
        evaluation["tiny"]["nats_per_word"] < evaluation["bigram"]["nats_per_word"]
    ) else "биграммный метод"
    initial = float(curve[0]["val_loss"])
    final = float(curve[-1]["val_loss"])
    lines = [
        "# Лабораторная работа № 2. Свой трансформер: обучение и генерация",
        "",
        "**Автор:** Измайлов С. В.  ",
        "**Курс:** Технологии глубокого обучения и нейронных сетей  ",
        "**Данные:** Л. Н. Толстой, «Война и мир»",
        "",
        "## 1. Что сделано",
        "",
        "В одном `pt02/run.py` реализован decoder-only Transformer на PyTorch.",
        "Корпус нормализуется, последние 10% слов остаются для проверки.",
        "Используются 1500 обученных в первой работе слияний BPE из `pt01/artifacts/bpe.json`.",
        "Слова кодируются последовательностями BPE-токенов с маркером конца слова `</w>`.",
        "",
        "Модель содержит эмбеддинги токенов и позиций, 4 блока, в каждом 4 головы",
        "причинного внимания (Q/K/V, softmax, нижняя треугольная маска), MLP,",
        "LayerNorm и остаточные связи. Готовые классы внимания не использовались.",
        "Обучение: AdamW, cross-entropy на предсказании следующего токена, фиксированный seed.",
        "Реализованы генерация greedy, температуры 0.7/1.5, top-p 0.9,",
        "поиск зацикливания и сравнение с биграммами при сглаживании α=0.01.",
        "",
        "Запуск: `python pt02/run.py` — полный режим;",
        "`python pt02/run.py --fast` — быстрый проверочный режим.",
        "Артефакты лежат в `pt02/artifacts/`; веса нейросети не сохраняются.",
        "",
        "## 2. Что получилось",
        "",
        f"Результаты **{mode}** прогона: **{config['n_params']:,}** обучаемых параметров, "
        f"словарь из **{config['vocab_size']}** токенов,",
        f"**{config['steps']}** шагов, батч **{config['batch']}**,",
        f"время обучения **{config['train_minutes']:.2f} мин** "
        f"на устройстве `{config['device']}`.",
        "",
        "### Кривая обучения",
        "",
        "| Шаг | Train loss | Validation loss |",
        "|---:|---:|---:|",
    ]
    for row in curve:
        lines.append(
            f"| {int(row['step'])} | {float(row['train_loss']):.3f} | "
            f"{float(row['val_loss']):.3f} |"
        )
    lines += [
        "",
        f"Validation loss снизился с **{initial:.3f}** до **{final:.3f}**.",
        "",
        "### Образцы по ходу обучения",
        "",
        "Одна и та же затравка «князь андрей», 60 новых BPE-токенов, температура 0.8:",
        "",
    ]
    for row in samples["samples"]:
        # Все строки имеют исходную затравку; тексты содержат лишь слова/пробелы.
        lines.extend([f"**Шаг {row['step']}**", "", f"> {row['text']}", ""])

    lines.extend([
        "### Способы генерации",
        "",
        "| Режим | Температура | Top-p | Первое повторение четверки |",
        "|---|---:|---:|---:|",
    ])
    for row in generation["runs"]:
        p = "—" if row["top_p"] is None else str(row["top_p"])
        loop = row.get("loop_start")
        loop_text = "—" if row["name"] != "greedy" else (
            "не найдено" if loop is None else str(loop)
        )
        lines.append(f"| {row['name']} | {row['temperature']} | {p} | {loop_text} |")
    lines.extend([
        "",
        "Полные тексты и номера выбранных токенов лежат в `artifacts/generation.json`.",
        "",
        "### Сравнение моделей",
        "",
        f"Первые **{evaluation['words']}** слов отложенной части корпуса:",
        "",
        "| Модель | Оценено токенов/переходов | Нат/слово | Perplexity/слово |",
        "|---|---:|---:|---:|",
    ])
    for name, title in (("bigram", "Биграммы, α=0.01"), ("tiny", "Трансформер")):
        row = evaluation[name]
        lines.append(
            f"| {title} | {row['tokens']} | {row['nats_per_word']:.3f} | "
            f"{row['ppl_per_word']:.2f} |"
        )
    lines += [
        "",
        f"По этому показателю выиграл **{winner}**: меньше нат на слово означает",
        "более высокую вероятность проверочного текста.",
        "Это не очевидно заранее: у трансформера около миллиона обучаемых параметров,",
        "у счётчиков — множество отдельных частотных переходов между словами.",
        "Для обоих методов сумма отрицательных логарифмов разделена на одинаковое",
        "число проверочных слов, хотя один метод предсказывает BPE-токены, другой — слова.",
        "Первое слово отрывка используется как контекст и не оценивается ни одним методом.",
        "",
        "## 3. Что не получилось и почему",
        "",
        "Даже после обучения модель генерирует обрывки слов, повторения и фразы,",
        "которые не всегда согласованы по смыслу. Данных примерно 750 тысяч BPE-токенов,",
        "контекст ограничен 128 токенами, а сама модель очень маленькая.",
        "Она раньше выучивает частые сочетания, чем устойчивый длинный сюжет.",
        "",
        "Жадный режим на каждом шаге берёт самый вероятный токен без случайности.",
        "Поэтому, попав в повторяющийся контекст, он может продолжать цикл.",
        "Температура 0.7 обычно снижает случайность; 1.5 делает текст разнообразнее,",
        "но добавляет бессмысленные сочетания. Top-p 0.9 отбрасывает хвост",
        "низких вероятностей, сохраняя случайный выбор из основной массы.",
        "Обнаружение повторной четверки ещё не доказывает бесконечный цикл,",
        "но позволяет зафиксировать ранний признак повторения.",
        "",
        "Бонусы Qwen, KV-кэша и масштабирующих экспериментов не выполнялись:",
        "цель работы — реализация собственного трансформера.",
        "",
    ]
    (HERE / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print("Сформирован отчёт pt02/README.md из реальных артефактов", flush=True)

def main() -> None:
    """Разобрать параметры запуска и выполнить доступный этап работы."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="200 шагов вместо 2000")
    parser.add_argument(
        "--train-only", action="store_true",
        help="обучить модель и сохранить кривую потерь (без генерации)",
    )
    parser.add_argument(
        "--generate", action="store_true",
        help="обучить модель и сохранить образцы и четыре режима генерации",
    )
    parser.add_argument("--bpe", type=Path, default=BPE_FILE, help="путь к bpe.json")
    parser.add_argument(
        "--inspect-data", action="store_true",
        help="проверить подготовку текста и BPE без обучения",
    )
    parser.add_argument(
        "--inspect-model", action="store_true",
        help="проверить архитектуру трансформера без обучения",
    )
    args = parser.parse_args()

    if args.inspect_model:
        inspect_model(args.bpe)
        return

    if args.inspect_data:
        inspect_data(args.bpe)
        return

    if args.train_only and args.generate:
        parser.error("Укажите только один режим: --train-only или --generate")

    if args.train_only:
        train_model(args.bpe, fast=args.fast)
        return

    if args.generate:
        model, tokenizer, _, _ = train_model(
            args.bpe, fast=args.fast, record_samples=True,
        )
        save_generation(model, tokenizer, fast=args.fast)
        return

    # Без специальных флагов выполняем весь контракт задания одним запуском.
    model, tokenizer, train_words, val_words = train_model(
        args.bpe, fast=args.fast, record_samples=True,
    )
    save_generation(model, tokenizer, fast=args.fast)
    save_evaluation(model, tokenizer, train_words, val_words, fast=args.fast)
    write_readme()


if __name__ == "__main__":
    main()
