# ============================================================================
# Файл: run.py
# Создан: 19.11.2026
# Автор: Измайлов С.В.
# Проект: Технологии глубокого обучения и нейронных сетей, работа pt02
# Описание: Этапы 1–3 второй лабораторной: подготовка BPE-данных,
#           собственный decoder-only Transformer и цикл обучения с оценкой loss.
# ============================================================================
"""Готовить данные, строить трансформер и обучать его предсказывать токены."""

import argparse
import csv
import json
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
    bpe_file: Path, fast: bool,
) -> tuple[TinyTransformer, BPETokenizer, list[str], list[str]]:
    """Обучить трансформер и сохранить параметры запуска и кривую потерь.

    Args:
        bpe_file: Результат токенизации первой лабораторной.
        fast: 200 шагов по 16 окон вместо 2000 шагов по 32 окна.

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


def main() -> None:
    """Разобрать параметры запуска и выполнить доступный этап работы."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="200 шагов вместо 2000")
    parser.add_argument(
        "--train-only", action="store_true",
        help="обучить модель и сохранить кривую потерь (без генерации)",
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

    if args.train_only:
        train_model(args.bpe, fast=args.fast)
        return

    # Генерация и сравнение появятся в следующих коммитах. Пока оставляем
    # заглушку, чтобы CI не считал частичную лабораторную полностью сданной.
    raise NotImplementedError("Генерация и сравнение моделей будут добавлены позже")


if __name__ == "__main__":
    main()
