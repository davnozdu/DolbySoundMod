# DolbySoundMod (KernelSU)

[![GitHub Sponsors](https://img.shields.io/badge/GitHub%20Sponsors-%D0%BE%D1%82%20%245-EA4AAA?labelColor=24292f&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/davnozdu) [![PayPal](https://img.shields.io/badge/PayPal-%D0%BF%D0%BE%D0%B4%D0%B4%D0%B5%D1%80%D0%B6%D0%B0%D1%82%D1%8C%20%D0%BF%D1%80%D0%BE%D0%B5%D0%BA%D1%82-00457C?labelColor=0070ba&logo=paypal&logoColor=white)](https://paypal.me/davnozdu) [![ЮMoney](https://davnozdu.github.io/support/badges/yoomoney.svg)](https://yoomoney.ru/to/41001241988579)

Порт бинаурального 7.1 / HRTF-аудиопроцессора из Ally Sound Lab на Android в виде независимого модуля KernelSU с выбором приложений через WebUI.

Тумблер «Автоэквалайзер» в WebUI включает фоновый анализ для приложений с активным профилем. На SM8850 YAMNet распознаёт речь на Hexagon с резервным выполнением на CPU. MusiCNN уточняет жанр музыки на CPU. Коррекция меняется плавно. Автоэквалайзер работает вместе с нейросетью StemgenRT и точным апмиксом 7.1. У каждой функции свой тумблер.

## Возможности
- **Не зависит от внешних модулей** (не требует Zygisk / LSPosed) и **не ломает `AutoSystemBoost`** — `post-fs-data.sh` аккуратно дополняет текущий `audio_effects_config.xml`.
- **Выбор приложений через KernelSU WebUI**: нажмите **«+ Выбрать приложение»** (например, `com.google.android.youtube`) и задайте профиль:
  - **Игра (`game`)** — точная локализация, сухая комната (`RT60 = 0.22s`), без компрессии, только look-ahead лимитер.
  - **Фильм (`movie`)** — усиление диалогов (`+2 dB`), более объёмная комната (`RT60 = 0.40s`), левелер `-20 LUFS` + компрессор `3:1` + лимитер.
  - **Музыка (`music`)** — широкая сцена (`RT60 = 0.25s`), без акцента на центр и без компрессии динамики.
  - **Выкл (`off`)** — отключено.
- **Типы выхода**: `Авто` (определяется по `dumpsys audio`), `Наушники` (HRTF KU100), `Динамики` (CrosstalkWidener + задержка тылов), `Очки` (HRTF + подъём баса `+2 dB`).
- **Нейросепаратор StemgenRT**: на Qualcomm SM8850 состояние GRU считается на CPU в FP32, а спектральную маску вычисляет Hexagon V81. Если QNN недоступен, сепаратор работает на CPU. [Замеры на OnePlus CPH2745](docs/NPU.md)

## Установка

Скачайте [DolbySoundMod.zip](https://github.com/davnozdu/DolbySoundMod/releases/latest/download/DolbySoundMod.zip), установите модуль в KernelSU и перезагрузите телефон. В WebUI выберите приложение, задайте профиль «Фильм» и включите «Нейросеть».

## Сборка
Сборка выполняется автоматически в GitHub Actions (`.github/workflows/build.yml`):
1. Генерация `dsp/hrir_ku100.hpp` из `SADIE_KU100_DFC_256_order_fir_48000.sofa`.
2. Клонирование AIDL-определений из AOSP (`android.hardware.audio.effect`, `android.hardware.audio.common`, `android.hardware.common`, `android.hardware.common.fmq`, `android.media.audio.common.types`, `android.media.audio.eraser.types`) и C++-заголовков `libbinder_ndk` (в NDK их нет).
3. Компиляция AIDL в NDK C++ (`--lang=ndk --stability=vintf --min_sdk_version=35`) и сборка одного самодостаточного `liballysoundaidl.so` (`arm64-v8a`): все сгенерированные единицы трансляции + DSP + эффект, libc++ статически, из внешних зависимостей — только системные `libbinder_ndk`, `liblog`, `libm`, `libdl`, `libc`.
4. Компиляция `AllySoundCtl.dex`.
5. Экспорт и проверка графов для QNN, упаковка библиотек и моделей в `DolbySoundMod.zip` для KernelSU.

## Как эффект попадает в систему
На устройствах с QTI-прошивкой (OnePlus/Oppo, этот случай) вендорный effect-HAL **не** подхватывает библиотеки, добавленные в `audio_effects*.xml`: он пишет `parseLibrary can't find …` даже про стоковые библиотеки, которые лежат в его же каталоге, и создаёт только то, что вкомпилировано в него или загружено под известным ему именем. Поэтому модуль:

1. ставит свою копию библиотеки в `/vendor/lib64/soundfx` (staging с копированием, а не bind-файлами — bind-файл читается как 0 байт после bind каталога);
2. патчит `audio_effects_config.xml` и sku `audio_effects.xml` (на случай прошивок, где конфиг реально работает);
3. **больше не занимает** Oplus-слот: подмена `libOplusAudioxAidl.so` выключена по умолчанию, см. ниже.

### Почему подмена Oplus-слота выключена
Вендорная политика вешает эффект из этого слота на **глобальную** выходную цепочку и никогда не вызывает для него `open()`. Наш инстанс в результате висел в цепочке без открытой статус-очереди и на каждом буфере возвращал `invalid efGroup` — до 25 ошибок в секунду, что слышно как затыки, при нулевой обработке звука. Стоковая библиотека в этом слоте ведёт себя нормально, поэтому она и остаётся на месте.

Включить эксперимент обратно (для отладки, не для повседневного использования):

```
su -c 'touch /data/adb/allysound/enable_oplus'
# затем перезагрузка
```

Выключить: `rm /data/adb/allysound/enable_oplus` + перезагрузка. Старый флаг `disable_oplus` тоже уважается.

По умолчанию список приложений пуст. Эффект подключается к сессиям приложений, добавленных в WebUI.

## Поддержать проект

Проект делается в свободное время и бесплатно. Если он сэкономил вам время — можно отблагодарить:

[![GitHub Sponsors](https://img.shields.io/badge/GitHub%20Sponsors-%D0%BE%D1%82%20%245-EA4AAA?labelColor=24292f&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/davnozdu) [![PayPal](https://img.shields.io/badge/PayPal-%D0%BF%D0%BE%D0%B4%D0%B4%D0%B5%D1%80%D0%B6%D0%B0%D1%82%D1%8C%20%D0%BF%D1%80%D0%BE%D0%B5%D0%BA%D1%82-00457C?labelColor=0070ba&logo=paypal&logoColor=white)](https://paypal.me/davnozdu) [![ЮMoney](https://davnozdu.github.io/support/badges/yoomoney.svg)](https://yoomoney.ru/to/41001241988579)

Спонсорство по желанию: код и релизы остаются открытыми для всех.
