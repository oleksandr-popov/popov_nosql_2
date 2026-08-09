# Домашнє завдання: Семантичний пошук за науковими статтями (Pinecone)

Підхід до виконання: **намагатися отримати вищий бал шляхом доопрацювання роботи відповідно до фідбеку ментора.**

## Частина 1 — Підготовка даних і вибір інструментів

### 1. Чим Pinecone відрізняється від Qdrant і Chroma за моделлю розгортання, ліцензією і продуктивністю? У якому сценарії ви б обрали кожен із них?

Pinecone — це "SaaS-native" рішення. Його головна відмінність у тому, що він повністю керований (managed): вам не потрібно думати про сервери, шардування чи бекапи, але він має закритий вихідний код.

Qdrant та Chroma — це Open Source рішення, які можна розгорнути локально в Docker або в кубернетісі.

Qdrant написаний на Rust, тому він надзвичайно швидкий і підтримує складну фільтрацію метаданих, тоді як Chroma орієнтована на максимальну простоту ("AI-native") і часто використовується для швидкого прототипування RAG-систем.

Я б обрав Pinecone, якщо мені потрібен production-ready пошук "на вчора" без системного адміністрування. Qdrant — якщо дані чутливі й мають залишатися в нашому контурі (Self-hosted) при високому навантаженні. Chroma — для легких локальних проєктів або коли бюджет обмежений, а обсяги даних невеликі.

### 2. Чому саме specter2_base?

Універсальні моделі на кшталт all-MiniLM-L6-v2 навчені на коротких реченнях із соцмереж, Reddit або Wikipedia. Наукові тексти мають специфічну термінологію та логічні зв'язки, які звичайна модель може "не викупити". Модель specter2_base від Allen Institute for AI спеціально розроблена для наукових документів. Згідно з карткою моделі на HuggingFace: "SPECTER is trained on a large-scale citation graph... it learns to represent scientific papers based on their titles and abstracts by leveraging citation links as a signal of semantic relatedness." Вона "розуміє" не просто слова, а те, як наукові ідеї пов'язані між собою через цитування.

### 3. Що написано у картці моделі про рекомендовану метрику схожості? Чому це важливо при створенні індексу?

У картці моделі specter2_base (як і для більшості моделей на базі Transformer) рекомендованою метрикою є Cosine Similarity (косинусна схожість). Оскільки модель очікує, що вектори будуть порівнюватися за кутом між ними, а не за їхньою довжиною, це критично важливо при налаштуванні індексу в Pinecone. Якщо створити індекс з метрикою Euclidean (L2), то якість пошуку може значно впасти, оскільки модель була "заточена" під оптимізацію косинусної відстані під час навчання. Правильна метрика гарантує, що найбільш релевантні статті дійсно опиняться у топі видачі.

### 4. Поясніть, чому при використанні нормалізованих ембеддингів (одиничної довжини) косинусна схожість (cosine similarity) еквівалентна скалярному добутку (dot product)?

Косинусна схожість вимірює кут між векторами, тоді як скалярний добуток — це проєкція одного вектора на інший. При нормалізації довжина векторів стає одиничною, і вони починають лежати на поверхні гіперсфери. У цьому випадку кут і довжина проєктуються одночасно, тому обидві метрики дають однаковий результат. Математично це можна довести наступним чином: $$cos(\theta) = \frac{A \cdot B}{\|A\| \|B\|} = \frac{A \cdot B}{1 \cdot 1} = A \cdot B$$

---

#### Вивід скрипту `01_prepare_data.py`

```text
Читаємо датасет: 10000it [00:00, 137492.92it/s]
Завантажено статей:10000

Розподіл за категоріями (топ-10):
category
astro-ph              1838
hep-th                 680
hep-ph                 671
quant-ph               564
gr-qc                  350
cond-mat.mes-hall      307
cond-mat.str-el        292
cond-mat.mtrl-sci      291
cond-mat.stat-mech     271
math.AG                209
Name: count, dtype: int64

Розподіл за роками:
year
2007    10000
Name: count, dtype: int64

Приклад запису:
{'id': '0704.0001', 'title': 'Calculation of prompt diphoton production cross sections at
Tevatron and LHC energies', 'authors': 'BalázsC., BergerE. L., NadolskyP. M., YuanC. -P.',
'year': 2007, 'category': 'hep-ph', 'abstract': 'A fully differential calculation in
perturbative quantum chromodynamics is presented for the production of massive photon
pairs at hadron colliders...'}

Збережено вdata/arxiv_subset.parquet
```

> **Зауваження:** у снапшоті arXiv записи відсортовані за датою, тому перші 10000 рядків — це майже виключно статті 2007 року. Це впливає на фільтрацію у частині 3 (див. нижче).

#### Вивід скрипту `02_embed.py`

```text
No sentence-transformers model found with name allenai/specter2_base. Creating a new one with mean pooling.
Завантаження даних з data/arxiv_subset.parquet...
Підготовка текстів для кодування...
Завантаження моделі allenai/specter2_base на пристрій: cuda...
Генерація ембеддингів для 10000 записів (batch_size=64)...
Batches: 100%|██████████| 157/157 [00:31<00:00, 5.02it/s]

--- Статистика ---
Загальна кількість ембеддингів: 10000
Розмірність ембеддингів: 768
Норма першого ембеддингу: 1.0000 (очікується ~1.0)
------------------

Створено директорію: embeddings
Ембеддинги успішно збережені у embeddings/embeddings.npy
```

## Частина 2 — Завантаження даних і метадані

Скрипт `03_load_to_pinecone.py` створює індекс `arxiv-papers` (dimension 768, metric cosine, Serverless AWS us-east-1), якщо він не існує, і завантажує вектори батчами по 200 з прогрес-баром. Як унікальний ідентифікатор вектора використовується `row["id"]` — справжній arXiv-ідентифікатор статті (`0704.0001`), який не змінюється при додаванні/видаленні рядків. Метадані: `arxiv_id`, `title`, `abstract` (до 500 символів), `authors` (до 200 символів), `year`, `category`.

Чому `abstract` обрізається до 500 символів? Pinecone обмежує сумарний розмір метаданих одного вектора до 40 KB. Повний текст анотації зберігається окремо (у parquet-файлі) і підтягується за ID після пошуку.

#### Вивід скрипту `03_load_to_pinecone.py`

```text
Індекс 'arxiv-papers' вже існує.
Завантаження локальних даних...
Починаємо завантаження 10000 векторів у Pinecone...
Upserting to Pinecone: 100%|██████████| 50/50 [00:33<00:00, 1.48it/s]

Завантаження завершено!
Загальна кількість векторів в індексі: 10000
```

## Частина 3 — Пошукові запити

### 1. Чи збігаються топ-5 для cosine і dot product і чому?

Так, результати ідентичні. Оскільки на етапі створення ембеддингів ми використали параметр normalize_embeddings=True, кожен вектор має одиничну довжину ($\|\mathbf{v}\| = 1$).

Математично косинусна схожість розраховується як:$$\text{cosine\_sim}(\mathbf{A}, \mathbf{B}) = \frac{\mathbf{A} \cdot \mathbf{B}}{\|\mathbf{A}\| \|\mathbf{B}\|}$$Якщо знаменник дорівнює 1, то формула спрощується до звичайного скалярного добутку ($\mathbf{A} \cdot \mathbf{B}$). Тому ранжування результатів буде однаковим. Це підтверджується й практично: у виводі скрипту 04 топ-5 індексів для Cosine і Dot Product повністю збігся — `[378, 3350, 4115, 610, 3181]`.

### 2. Чи відрізняються результати для L2 і чому?

Ні, результати для L2 (евклідової відстані) будуть такими самими, як і для косинусної схожості, за умови нормалізації векторів. Геометрично всі нормалізовані вектори лежать на поверхні одиничної гіперсфери. На цій сфері чим менша відстань між двома точками по прямій (L2), тим менший кут між векторами, що йдуть до цих точок (Cosine).

Зв'язок описується формулою:$$d_{L2}^2 = 2 - 2 \cdot \text{cosine\_sim}$$Мінімізація $d_{L2}$ еквівалентна максимізації косинусної схожості.

### 3. Що сталося б, якби ембеддинги не були нормалізовані?

Якби вектори мали різну довжину:

Dot Product почав би надавати перевагу "довгим" векторам. У наукових текстах це могли б бути статті з дуже специфічною або часто повторюваною термінологією, яка "розтягує" вектор, навіть якщо за змістом він менш релевантний.

L2-distance фокусувався б на абсолютній відстані. Вектори схожої тематики, але різної інтенсивності (наприклад, короткий заголовок vs довга анотація), могли б опинитися далеко один від одного.

Cosine Similarity залишився б найнадійнішою метрикою, оскільки він за визначенням ігнорує довжину вектора і зважає лише на напрямок (семантику).

> **Пояснення відмінностей у пошуку з фільтрацією.** У нашому корпусі всі 10000 статей — 2007 року (див. вивід скрипту 01). Тому:
> - приклад A (`reinforcement learning`, `year >= 2021`, `cs.LG`) повернув **порожній** результат — за фільтром року в корпусі просто немає жодної статті;
> - приклад B (`neural networks`, `year < 2015`) повернув результати — під фільтр року підпадають усі статті, і пошук знайшов найближчі за змістом (RBFNN, Evolutionary Neural Gas, Multilayer Perceptron тощо).
> Це показує важливість фільтрації: вона звужує пошук до підмножини і дозволяє виключати "неактуальні" документи, але її ефективність напряму залежить від покриття метаданих корпусу.

#### Вивід скрипту `04_search.py`

```text
No sentence-transformers model found with name allenai/specter2_base. Creating a new one with mean pooling.
Ініціалізація...
Виконуємо пошук за запитом: 'teaching machines to recognize objects in pictures'

--- Результати: Семантичний пошук ---
1. [cond-mat.soft] Capturing knots in polymers (2007.0)
   Score: 0.8294
   Abstract: This paper visualizes a knot reduction algorithm...
2. [physics.ins-det] Symbolic sensors : one solution to the numerical-symbolic interface (2007.0)
   Score: 0.8260
   Abstract: This paper introduces the concept of symbolic sensor as an extension of the
smart sensor one. Then, the links between the physical world and the symbo...
3. [math.HO] The Mathematics (2007.0)
   Score: 0.8254
   Abstract: This is an essay that considering the knowledge structure and language of a
different nature, attempts to build on an explanation of the object of stu...
4. [physics.comp-ph] Modeling the field of laser welding melt pool by RBFNN (2007.0)
   Score: 0.8181
   Abstract: Efficient control of a laser welding process requires the reliable prediction
of process behavior. A statistical method of field modeling, based on
no...
5. [nlin.CD] Python for Education: Computational Methods for Nonlinear Systems (2007.0)
   Score: 0.8142
   Abstract: We describe a novel, interdisciplinary, computational methods course that
uses Python and associated numerical and visualization libraries to enable
s...

Виконуємо пошук з фільтрацією...

--- Результати: RL | >= 2021 | cs.LG ---

--- Результати: Neural Networks | < 2015 ---
1. [physics.comp-ph] Modeling the field of laser welding melt pool by RBFNN (2007.0)
   Score: 0.8354
   Abstract: Efficient control of a laser welding process requires the reliable prediction
of process behavior. A statistical method of field modeling, based on
no...
2. [physics.gen-ph] Evolutionary Neural Gas (ENG): A Model of Self Organizing Network from
  Input Categorization (2007.0)
   Score: 0.8346
   Abstract: Despite their claimed biological plausibility, most self organizing networks
have strict topological constraints and consequently they cannot take int...
3. [cs.AI] Fuzzy Artmap and Neural Network Approach to Online Processing of Inputs
  with Missing Values (2007.0)
   Score: 0.8337
   Abstract: An ensemble based approach for dealing with missing data, without predicting
or imputing the missing values is proposed. This technique is suitable fo...
4. [math.ST] Multilayer Perceptron with Functional Inputs: an Inverse Regression
  Approach (2007.0)
   Score: 0.8304
   Abstract: Functional data analysis is a growing research field as more and more
practical applications involve functional data. In this paper, we focus on the
m...
5. [cs.CV] Automatic Detection of Pulmonary Embolism using Computational
  Intelligence (2007.0)
   Score: 0.8284
   Abstract: This article describes the implementation of a system designed to
automatically detect the presence of pulmonary embolism in lung scans. These
images ...

Порівняння метрик схожості на локальних даних...

ТОП-5 за метриками (індекси статей):
Cosine Similarity: [378, 3350, 4115, 610, 3181]
Dot Product:       [378, 3350, 4115, 610, 3181]
L2 Distance:       [378, 3350, 4115, 610, 3181]

Результат: Cosine та Dot Product ідентичні (завдяки нормалізації).
Результат: L2 дає той самий порядок релевантності, що й Cosine.
```

## Частина 4 — Chunking

### 1. Яка стратегія дає більш осмислені чанки?

Semantic chunking (у нашому випадку — групування за реченнями) зазвичай дає значно кращі результати. Оскільки речення є завершеною думкою, модель ембеддингів отримує цілісний контекст. При Fixed-size chunking ми ризикуємо розрізати ключову фразу або термін, що призведе до втрати сенсу обох половинок чанка.

### 2. Чи є випадки розрізаних речень і як це впливає на ембеддинги?

Так, у стратегії Fixed-size речення розрізаються майже завжди.

Вплив: Ембеддинг стає "шумним". Якщо речення "The model achieved state-of-the-art results in computer vision" розрізати після слова "results", перший чанк не знатиме галузі (computer vision), а другий не знатиме, про що йде мова. Це знижує точність семантичного пошуку, оскільки вектор чанка зміщується в бік випадкових слів.

### 3. Як розмір overlap впливає на кількість чанків і покриття тексту?

- Кількість чанків: Чим більший overlap (перекриття), тим більше чанків створюється для одного й того самого тексту. Це збільшує витрати на зберігання в Pinecone.

- Покриття: Overlap допомагає зберегти контекст на "швах". Якщо важлива інформація знаходиться на межі двох чанків, завдяки перекриттю вона повністю потрапить хоча б в один із них (або в обидва), що гарантує, що запит користувача знайде цей фрагмент.

#### Вивід скрипту `05_chunking.py`

```text
No sentence-transformers model found with name allenai/specter2_base. Creating a new one with mean pooling.

Обробка для arxiv-chunks-fixed...
  100%|██████████| 30/30 [00:02<00:00, 12.22it/s]

Обробка для arxiv-chunks-semantic...
  100%|██████████| 30/30 [00:02<00:00, 12.77it/s]

====================
ПОШУК: 'experimental verification of neural network stability'

--- Результати з arxiv-chunks-fixed ---
Score: 0.7902 | Ages for illustrative field stars using gyrochrono...
Chunk: interface sequence, the unifying feature of the rotational observations of cluster and field stars that makes the techni...

Score: 0.7850 | Absolute Calibration and Characterization of the M...
Chunk: This work shows that the MIPS 70 micron array produces accurate, well calibrated photometry and validates the MIPS 70 mi...

Score: 0.7792 | Ages for illustrative field stars using gyrochrono...
Chunk: We here develop an improved way of using a rotating star as a clock, set it using the Sun, and demonstrate that it keeps...

--- Результати з arxiv-chunks-semantic ---
Score: 0.7930 | Ages for illustrative field stars using gyrochrono...
Chunk: We first
demonstrate the reality of the interface sequence, the unifying feature of the
rotational observations of clust...

Score: 0.7887 | Ages for illustrative field stars using gyrochrono...
Chunk: We here develop an improved way of using a rotating star as a clock, set it
using the Sun, and demonstrate that it keeps...

Score: 0.7774 | Is Modified Gravity Required by Observations? An E...
Chunk: As an example, the best-fit
flat Dvali-Gabadadze-Porrati (DGP) model approximated by our parametrization
lies beyond the...
```

## Частина 5 — Гібридний пошук

### 1. Який метод дав кращий результат і чому?

На нашому корпусі (перші 10000 статей снапшоту — переважно фізика/математика 2007 року) жоден із методів не знайшов "справжні" статті по BERT або sentiment analysis — таких статей просто немає у підмножині. Тому результати варто порівнювати за відносною якістю:

- **BM25** виграв на запитах із точними термінами. Наприклад, для "BERT fine-tuning" він повернув статті, де буквально зустрічається фраза "fine-tuning" (NMSSM Solution to the Fine-Tuning Problem, Fine-Tuning in Brane-antibrane Inflation) — лексичний збіг.
- **Векторний пошук** виграв на концептуальних запитах. Для "Yann LeCun convolutional networks" він повернув семантично близькі праці з нейронних мереж (Multilayer Perceptron with Functional Inputs), хоча жодного слова із запиту в заголовку не було.
- **Гібридний пошук (RRF)** виявився найбільш стабільним: він поєднує обидва джерела і дає найбільш "збалансовану" видачу, зокрема знаходить документи, які добре оцінені обома методами одночасно.

### 2. Чи є документи в топ-5 гібридного пошуку, яких немає в топ-5 окремих методів, і чому?

Так. Найяскравіший приклад — запит "Yann LeCun convolutional networks": стаття **Optimization in Gradient Networks** потрапила на 1-ше місце у гібридній видачі з RRF-скором 0.0303, хоча не була у топ-3 жодного з методів окремо (вона була приблизно на 4-му місці в BM25 і на ~8-му у векторному пошуку). Сумарний скор `1/64 + 1/68 = 0.0303` обігнав усіх "лідерів" окремих списків (по 0.0164).

Це і є ефект синергії RRF: документ, який обидва методи вважають "досить релевантним" (середні позиції в обох списках), отримує вищий сумарний бал, ніж документ, що посів 1-ше місце лише в одному зі списків. Так гібридний пошук знаходить "впевнених середнячків" — найбільш збалансовані кандидати.

### 3. Як зміна параметра k в RRF впливає на видачу (наприклад, k=60 vs k=1)?

Параметр $k$ у формулі $1/(k + rank)$ діє як «згладжувач»: При $k=1$: Позиція в топі має величезну вагу. Різниця між 1-м та 2-м місцем колосальна ($1/2$ проти $1/3$). Це змушує систему надто сильно довіряти лідерам кожного списку. При $k=60$ (стандарт): Вага позицій зменшується плавно. Це дає можливість документам, що знаходяться на 10-20 місцях, конкурувати з лідерами, якщо вони присутні в обох списках одночасно.

### Порівняльна таблиця: три запити × три методи

| Запит | BM25 (топ-3) | Vector (топ-3) | Hybrid RRF (топ-3 + скор) |
| :--- | :--- | :--- | :--- |
| **BERT fine-tuning** | 1. The NMSSM Solution to the Fine-Tuning Problem<br>2. Fine-Tuning in Brane-antibrane Inflation<br>3. Conformal dynamics in gauge theories | 1. Misere quotients for impartial games<br>2. Introduction to Phase Transitions in Random Optimization Problems<br>3. Abstract Convexity and Cone-Vexing Abstractions | 1. NMSSM Solution (0.0164)<br>2. Misere quotients (0.0164)<br>3. Fine-Tuning in Brane-antibrane Inflation (0.0161) |
| **Yann LeCun convolutional networks** | 1. On Punctured Pragmatic Space-Time Codes<br>2. Trellis-Coded Quantization<br>3. Response of degree-correlated scale-free networks | 1. Multilayer Perceptron with Functional Inputs<br>2. The Netsukuku network topology<br>3. Compositions of the Differential Operations | 1. **Optimization in Gradient Networks** (0.0303)<br>2. Punctured Pragmatic Space-Time Codes (0.0164)<br>3. Multilayer Perceptron (0.0164) |
| **making computers understand human emotions from text** | 1. An Automated Evaluation Metric for Chinese Text Entry<br>2. On the Development of Text Input Method<br>3. Towards Understanding the Origin of Genetic Languages | 1. Opinion Dynamics and Sociophysics<br>2. On the Development of Text Input Method<br>3. Extracting the hierarchical organization of complex systems | 1. On the Development of Text Input Method (0.0323)<br>2. An Automated Evaluation Metric for Chinese Text Entry (0.0164)<br>3. Opinion Dynamics and Sociophysics (0.0164) |

#### Вивід скрипту `06_hybrid_search.py`

```text
No sentence-transformers model found with name allenai/specter2_base. Creating a new one with mean pooling.
Будуємо BM25 індекс...

================================================================================
ЗАПИТ: BERT fine-tuning
================================================================================

[ТОП-3 BM25]
  1. The NMSSM Solution to the Fine-Tuning Problem, Precision Ele...
  2. Fine-Tuning in Brane-antibrane Inflation...
  3. Conformal dynamics in gauge theories via non-perturbative
  ...

[ТОП-3 VECTOR]
  1. Misere quotients for impartial games: Supplementary material...
  2. Introduction to Phase Transitions in Random Optimization Pro...
  3. Abstract Convexity and Cone-Vexing Abstractions...

[ГІБРИДНИЙ ТОП-5 (RRF)]
  1. Score: 0.0164 | The NMSSM Solution to the Fine-Tuning Problem, Precision Electroweak
  Constraints and the Largest LEP Higgs Event Excess (2007)
  2. Score: 0.0164 | Misere quotients for impartial games: Supplementary material (2007)
  3. Score: 0.0161 | Fine-Tuning in Brane-antibrane Inflation (2007)
  4. Score: 0.0161 | Introduction to Phase Transitions in Random Optimization Problems (2007)
  5. Score: 0.0159 | Conformal dynamics in gauge theories via non-perturbative
  renormalization group (2007)

================================================================================
ЗАПИТ: Yann LeCun convolutional networks
================================================================================

[ТОП-3 BM25]
  1. On Punctured Pragmatic Space-Time Codes in Block Fading Chan...
  2. Trellis-Coded Quantization Based on Maximum-Hamming-Distance...
  3. Response of degree-correlated scale-free networks to stimuli...

[ТОП-3 VECTOR]
  1. Multilayer Perceptron with Functional Inputs: an Inverse Reg...
  2. The Netsukuku network topology...
  3. The Compositions of the Differential Operations and Gateaux ...

[ГІБРИДНИЙ ТОП-5 (RRF)]
  1. Score: 0.0303 | Optimization in Gradient Networks (2007)
  2. Score: 0.0164 | On Punctured Pragmatic Space-Time Codes in Block Fading Channel (2007)
  3. Score: 0.0164 | Multilayer Perceptron with Functional Inputs: an Inverse Regression
  Approach (2007)
  4. Score: 0.0161 | Trellis-Coded Quantization Based on Maximum-Hamming-Distance Binary
  Codes (2007)
  5. Score: 0.0161 | The Netsukuku network topology (2007)

================================================================================
ЗАПИТ: making computers understand human emotions from text
================================================================================

[ТОП-3 BM25]
  1. An Automated Evaluation Metric for Chinese Text Entry...
  2. On the Development of Text Input Method - Lessons Learned...
  3. Towards Understanding the Origin of Genetic Languages...

[ТОП-3 VECTOR]
  1. Opinion Dynamics and Sociophysics...
  2. On the Development of Text Input Method - Lessons Learned...
  3. Extracting the hierarchical organization of complex systems...

[ГІБРИДНИЙ ТОП-5 (RRF)]
  1. Score: 0.0323 | On the Development of Text Input Method - Lessons Learned (2007)
  2. Score: 0.0164 | An Automated Evaluation Metric for Chinese Text Entry (2007)
  3. Score: 0.0164 | Opinion Dynamics and Sociophysics (2007)
  4. Score: 0.0159 | Towards Understanding the Origin of Genetic Languages (2007)
  5. Score: 0.0159 | Extracting the hierarchical organization of complex systems (2007)
```

## Частина 6 — Аналіз і висновки

### 1. Семантичний пошук vs BM25. Наведіть конкретні приклади запитів із вашої роботи, де кожен метод виграв. Сформулюйте загальне правило: для яких типів запитів варто надати перевагу кожному з них?

Конкретні приклади з нашої роботи:

**BM25 виграв** на запиті "BERT fine-tuning": лексичний пошук повернув статті, де буквально зустрічається "fine-tuning" (The NMSSM Solution to the Fine-Tuning Problem, Fine-Tuning in Brane-antibrane Inflation). Векторний пошук натомість повернув математичні праці (Misere quotients for impartial games), які не містять жодного слова із запиту. Тобто коли користувач шукає конкретний термін/абревіатуру, точний збіг слів цінніший, ніж семантична близькість.

**Векторний пошук виграв** на запиті "Yann LeCun convolutional networks": він повернув семантично дотичні праці з нейронних мереж (Multilayer Perceptron with Functional Inputs), тоді як BM25 знайшов абсолютно нерелевантні статті (Punctured Pragmatic Space-Time Codes) — бо жоден зі слів запиту не зустрічається у корпусі.

**Гібридний пошук виграв загалом** — приклад "Optimization in Gradient Networks": документ, який не був у топ-3 жодного методу окремо, став №1 у гібридній видачі завдяки синергії двох ранжувань (RRF).

Загальне правило: обирайте BM25, коли користувач знає, що шукає (назви, терміни, ID, імена) — він дає точні лексичні збіги. Обирайте векторний пошук, коли запит формулюється мовою понять, ідей або запитань. Для професійних систем найкращим рішенням завжди є гібридний пошук, який поєднує точність лексики і гнучкість семантики.

### 2. Вплив розміру чанка. Що відбувається з якістю пошуку, якщо чанк занадто маленький (10–15 слів)? Якщо занадто великий (500+ слів)? Чи є оптимальний розмір або він залежить від задачі?

Розмір фрагмента тексту безпосередньо впливає на точність "прицілювання" пошуку:

Занадто малий (10–15 слів): Призводить до втрати контексту. Вектор такого чанка стає занадто специфічним або "шумним". Наприклад, фраза "The results were significantly better" без контексту попереднього речення не має семантичної цінності.

Занадто великий (500+ слів): Створює ефект "розмиття" сигналу. Вектор намагається представити занадто багато ідей одночасно, через що він стає "середнім арифметичним" усіх тем у тексті й гірше матчиться з конкретними вузькими запитами.

Оптимальний розмір: Для наукових текстів це зазвичай 150–250 слів (приблизно один абзац). Це дозволяє зберегти закінчену думку, не перевантажуючи вектор зайвою інформацією. Універсального розміру не існує — він залежить від задачі (короткі запити → дрібніші чанки; пошук по цілих розділах → більші).

### 3. Невідповідна метрика. Що сталося б, якби ми створили індекс Pinecone з метрикою euclidean (L2), але використовували модель, яка повертає нормалізовані вектори? Обґрунтуйте відповідь математично: виведіть зв’язок між L2 і cosine для одиничних векторів.

Якби ми обрали метрику euclidean (L2) замість cosine для нормалізованих векторів, ранжування результатів (топ-5) не змінилося б, хоча самі значення відстаней були б іншими. Це пояснюється математичним зв'язком між ними. Для двох нормалізованих векторів $A$ та $B$ (де $\|A\| = 1$ та $\|B\| = 1$), квадрат евклідової відстані обчислюється так:$$d_{L2}^2 = \|A - B\|^2 = (A - B) \cdot (A - B)$$Розкриваємо дужки:$$d_{L2}^2 = \|A\|^2 + \|B\|^2 - 2(A \cdot B)$$Оскільки вектори одиничні, то $\|A\|^2 = 1$ та $\|B\|^2 = 1$:$$d_{L2}^2 = 1 + 1 - 2\cos(\theta) = 2 - 2\cos(\theta)$$Звідси бачимо пряму залежність: що більший косинус кута (вища схожість), то менша евклідова відстань. Мінімізація L2 монотонно еквівалентна максимізації cosine, тому Pinecone повернув би ті самі документи. Саме тому в проєкті індекс створений з метрикою `cosine` — універсальною для нормалізованих ембеддингів.

### 4. Обмеження Pinecone Starter. З якими обмеженнями безкоштовного тіру ви зіткнулися (або могли б зіткнутися)? Як би ви вирішили задачу, якби датасет був не 10000, а 10 мільйонів статей?

Безкоштовний тір Pinecone має жорстке обмеження на кількість векторів (до 100 000) та лише один активний індекс. У нашому випадку це створило практичні обмеження: три індекси проєкту (`arxiv-papers`, `arxiv-chunks-fixed`, `arxiv-chunks-semantic`) займають більшість квот безкоштовного тіру, а для датасету більшого за ~100 тисяч статей довелося б переходити на платний план. Крім того, сумарний розмір метаданих одного вектора обмежений 40 KB — тому анотації довелося обрізати до 500 символів.

Якби датасет зріс до 10 мільйонів статей:

- Інфраструктура: Знадобився б перехід на платні пода (Pods) або Serverless архітектуру з шардуванням (розподілом даних між кількома вузлами).
- Оптимізація: Я б використав Quantization (скалярне або продуктове квантування), щоб стиснути вектори. Це дозволило б тримати індекс в оперативній пам'яті меншого обсягу.
- Метадані: При 10 млн записів фільтрація за роком чи категорією стала б критично важливою для швидкодії, щоб не перебирати весь масив векторів.
- Альтернативи: Для такого масштабу я б розглянув self-hosted рішення на кшталт Qdrant або Milvus, які дозволяють гнучкіше керувати залізом та витратами.

## Знімки екрану результатів виконання скриптів

Scripts 1-3

![Scripts 1-3](screens/script1-3.png)

Script 4

![Script 4](screens/script4.png)

Script 5

![Script 5](screens/script5.png)

Script 6

![Script 6](screens/script6.png)
