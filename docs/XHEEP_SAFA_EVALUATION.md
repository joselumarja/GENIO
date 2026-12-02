# Evaluación De Pipelines HLS En X-HEEP Con SAFA

GENIO puede sintetizar un pipeline de imagen con Vitis HLS, integrarlo como acelerador
streaming en SAFA y medirlo mediante una simulación Verilator de GR-HEEP/X-HEEP.

## Síntesis FPGA Del Sistema

`XHeepFPGASynthesisTask`, exportada desde `genio_use_cases.xheep`, es una
alternativa a la simulación que consume el mismo artefacto HLS y utiliza el mismo
composer, checkout aislado y mecanismo Docker. Se añade después del step HLS:

```python
fpga_step = EvaluationStep(
    id="xheep_fpga_synthesis",
    task_class=XHeepFPGASynthesisTask,
    config={"composer": composer, "gr_heep_path": GR_HEEP_PATH,
            "docker_image": XHEEP_DOCKER_IMAGE, "fpga_board": "nexys-a7-100t"},
)
```

`mcu-gen` y `vivado-fpga` se ejecutan en la imagen Docker seleccionada, sobre el
mismo checkout. La imagen debe incluir el soporte `VIVADO_ROOT` de X-HEEP (para
pruebas locales, `ghcr.io/x-heep/x-heep/x-heep-toolchain:test`). Vivado se instala
en el host y se indica con `vivado_root` en la configuracion del step o mediante
`VIVADO_ROOT` / `XILINX_VIVADO`, en ese orden de prioridad. Por ejemplo:

```python
config={"composer": composer, "gr_heep_path": GR_HEEP_PATH,
        "docker_image": "ghcr.io/x-heep/x-heep/x-heep-toolchain:test",
        "vivado_root": Path("/home/joselu/Xilinx/2025.2/Vivado"),
        "fpga_board": "nexys-a7-100t"}
```

Se valida `settings64.sh` y se monta la instalacion en su misma ruta, en modo
lectura. Para los layouts `Xilinx/2025.2/Vivado` y `Xilinx/Vivado/2025.2` (tambien
AMD), se monta la raiz Xilinx/AMD para incluir componentes compartidos. El perfil
de la imagen activa Vivado y mantiene Python de Conda dentro del contenedor.
La instalacion debe incluir el dispositivo y la licencia necesarios.
El step FPGA de `use_cases/date_experiments/run.py` usa la imagen `test` por
defecto; se puede sustituir con `GENIO_XHEEP_FPGA_DOCKER_IMAGE` sin cambiar la
imagen de simulacion Verilator.
Sin `docker_image`, ambos comandos utilizan Conda local como antes.
Las placas admitidas son `pynq-z2`, `nexys-a7-100t`, `genesys2`,
`aup-zu3`, `zcu102` y `zcu104`. El flujo ejecuta `mcu-gen` y `vivado-fpga`;
este último también puede ejecutar implementación y generar un bitstream. Se
exige el informe de utilización de síntesis de Vivado y se guarda su ruta junto
con los logs y métricas en `artifacts/xheep_fpga_synthesis.json`.

Las métricas llevan el prefijo `xheep_fpga_synthesis.` además del ID del step,
por ejemplo `xheep_fpga_synthesis.xheep_fpga_synthesis.lut`. Se devuelven `lut`,
`ff`, `dsp`, `bram`, `bram_18k` y sus capacidades `available_*`; `uram` se incluye
si aparece en el informe. BRAM se expresa en bloques equivalentes de 18 Kb, como
en HLS. Estas cifras corresponden al sistema completo sintetizado, no al acelerador
aislado ni necesariamente a la utilización tras implementación.

El flujo completo es:

```text
evaluación funcional
    -> síntesis HLS con interfaz safa_fifo
    -> composición del overlay GR-HEEP
    -> generación de MCU
    -> compilación de Verilator
    -> compilación del firmware
    -> simulación y extracción de métricas
```

## Requisitos Del Host

El host de ejecución debe proporcionar:

- Un checkout existente de GR-HEEP, indicado mediante `gr_heep_path`.
- Docker accesible por el usuario y una imagen X-HEEP con el toolchain preparado.
- Alternativamente, sin `docker_image`, el entorno Conda local `core-v-mini-mcu`
  con el toolchain RISC-V y FuseSoC disponibles.
- Vitis y Vitis Libraries para el step HLS anterior.

El ejemplo `use_cases/insect_segmentation/run_random_search.py` (ejecutable desde la raiz con `python -m use_cases.insect_segmentation.run_random_search`) usa:

```python
GR_HEEP_PATH = Path("/home/joselu/Universidad/Doctorado/GEN-HEEP")
```

Las sesiones Python seleccionan la imagen mediante `XHEEP_DOCKER_IMAGE`, que se
pasa a `EvaluationStep.config["docker_image"]`. Los ejemplos permiten sobrescribirla
con `GENIO_XHEEP_DOCKER_IMAGE` y usan por defecto
`ghcr.io/x-heep/x-heep/x-heep-toolchain:v1.0.5`.

Cada comando usa un contenedor temporal con el checkout aislado montado en
`/workspace/x-heep`, conservando los resultados entre comandos en el host. Se
ejecuta con el UID/GID del usuario del host y `HOME=/tmp`, ademas de `LC_ALL=C`.
Si `docker info` anuncia `name=rootless`, se utiliza `--user 0:0`: en ese modo,
root dentro del contenedor se corresponde con el usuario del daemon en el host.
La deteccion se realiza una vez por tarea; si falla, no se lanza el contenedor.
Una shell
`/bin/bash -lc` carga el perfil de la imagen para activar Conda y las herramientas;
los argumentos se transmiten literalmente, sin interpolarlos como codigo shell.
La imagen debe aceptar comandos mediante su entrypoint y proporcionar ese perfil.
Los contenedores se eliminan al terminar y mediante `on_timeout` si vence el step.
En simulacion solo se monta el checkout; en sintesis FPGA tambien se monta la
instalacion Xilinx en modo lectura. Otras rutas externas absolutas y enlaces a
ficheros fuera de esos arboles no estan disponibles. Docker debe usar un daemon
local con acceso al workspace. `docker_tool` permite cambiar el ejecutable Docker.

Los archivos nacen con el propietario del host, sin `chown` recursivo ni contenedor
de reparacion al terminar o agotar el timeout. En caso de timeout solo se fuerza
la eliminacion del contenedor activo. Esta estrategia presupone un daemon local
rootless del mismo usuario o un daemon convencional sin remapeo adicional de UID.
No corrige permisos o propietarios de archivos antiguos.

La imagen debe permitir que el usuario seleccionado lea y ejecute las herramientas;
las imagenes antiguas con herramientas accesibles solo por root necesitan corregir
esos permisos o actualizarse. La lectura de logs, extraccion de metricas y limpieza
de workspaces permanecen en Python en el host.

Si no se proporciona `docker_image`, cada comando X-HEEP se ejecuta como:

```bash
conda run --no-capture-output -n core-v-mini-mcu <comando>
```

El entorno y el ejecutable pueden cambiarse con `conda_environment` y `conda_tool`.

## Configuración Del Workflow

```python
from pathlib import Path
from genio import EvaluationStep
from genio_use_cases.xheep import GRHeepConfigurationComposer, XHeepVerilatorSimulationTask

# Ejecutar desde la raiz del checkout; en otro directorio, indicar su ruta absoluta.
REPO_ROOT = Path.cwd().resolve()
STAGES = REPO_ROOT / "search_space/stages/definitions"

xheep_step = EvaluationStep(
    id="xheep_verilator_simulation",
    task_class=XHeepVerilatorSimulationTask,
    config={
        "composer": GRHeepConfigurationComposer(
            STAGES,
            templates_path=REPO_ROOT / "gr_heep_templates",
            application_name="genio_trans_flash_mem",
        ),
        "gr_heep_path": Path("/home/joselu/Universidad/Doctorado/GEN-HEEP"),
        "docker_image": "ghcr.io/x-heep/x-heep/x-heep-toolchain:v1.0.5",
    },
    timeout_seconds=1800,
)
```

El step consume el `HLSRTLArtifact` publicado como
`hls_image_pipeline_synthesis.rtl_hls_synthesis`, con
`artifact.data["interface"] == "safa_fifo"`. Es una subclase marcador de
`Artifact[Mapping[str, Any]]`: `data` incluye `origin`, `top_function`, `interface`
y los metadatos de imagen (`input_type`, `output_type`, dimensiones, NPC,
`input_words`, `output_words` y `bus_width` cuando estan disponibles). `files`
asocia claves logicas `verilog/<path>` o `vhdl/<path>` a los archivos RTL
existentes dentro del workspace de la task HLS. X-HEEP usa estos datos para
configurar la integracion y los archivos para instalar el RTL en el overlay.

El nombre de la aplicación se configura exclusivamente mediante
`GRHeepConfigurationComposer.application_name`. El step y la tarea de simulación lo
obtienen del compositor para generar el overlay y sustituir `{application_name}` en
los comandos, evitando configuraciones divergentes.

### Aplicaciones Y Flujos De Datos

Las tres plantillas seleccionables mantienen el mismo protocolo SAFA y de metricas,
pero cambian donde reside la entrada y donde termina la salida:

| `application_name` | Flujo esperado | Observaciones |
|---|---|---|
| `genio_trans_mem_mem` | SRAM -> DMA HW FIFO -> SAFA -> SRAM | La imagen embebida y el buffer de salida residen en memoria del sistema. |
| `genio_trans_mem_flash` | SRAM -> DMA HW FIFO -> SAFA -> SRAM de staging -> SPI flash | La salida se programa en W25Q128JW despues de terminar SAFA. `FLASH_OUTPUT_OFFSET` selecciona una region alineada a sector. |
| `genio_trans_flash_mem` | SPI flash -> FIFO RX SPI -> DMA HW FIFO -> SAFA -> SRAM | La imagen queda en la seccion flash-only y se lee por SPI estandar; la salida permanece en memoria. |

En `genio_trans_mem_flash` no se puede conectar directamente el stream de salida de
SAFA a la memoria SPI: W25Q128JW exige borrado de sectores, `WRITE ENABLE`, comandos
`PAGE PROGRAM`, limites de pagina y esperas de estado `BUSY`. El DMA HW FIFO no
implementa esa maquina de estados, por lo que el buffer SRAM de staging es parte del
flujo previsto. En `genio_trans_flash_mem`, en cambio, el FIFO RX del controlador SPI
si proporciona una fuente con backpressure utilizable directamente por el DMA.

Para seleccionar otro flujo solo cambia el compositor:

```python
composer = GRHeepConfigurationComposer(
    STAGES,
    templates_path=REPO_ROOT / "gr_heep_templates",
    application_name="genio_trans_mem_flash",
    application_defaults={"FLASH_OUTPUT_OFFSET": "0x00900000"},
)
```

Las plantillas GR-HEEP están en `gr_heep_templates` en la raíz del checkout;
el catálogo de stages está en `search_space/stages` y los recursos HLS en
`hls_templates` y `hls_implementations`. El paquete instalado solo contiene
código: el llamador debe proporcionar estos directorios de recursos.
Instalar `pip install -e '.[image_pipeline,xheep]'` para las dependencias
opcionales Python; Vitis y el checkout GR-HEEP se proporcionan por separado.

`application_defaults` debe contener un offset de salida solo para la variante que
escribe flash. No se configura un segundo nombre de aplicacion en
`EvaluationStep.config` como parametro adicional ni en `XHeepVerilatorSimulationTask`.

La secuencia predeterminada es:

```text
make mcu-gen
make verilator-build
make app PROJECT=<application_name seleccionado>
make verilator-run
```

El checkout se copia de forma aislada para cada individuo. Los enlaces simbólicos se
preservan. Se excluyen los directorios `.kilo` para que GR-HEEP no descubra plantillas
de otros checkouts dentro de `.kilo/worktrees`. En particular se conserva:

```text
sw/build -> ../hw/vendor/x-heep/sw/build
```

Ese enlace es parte del contrato de software externo de X-HEEP: el firmware se compila
en el build vendorizado y los targets de simulación lo consumen mediante `sw/build`.

## Overlay Generado

`GRHeepConfigurationComposer` genera o instala:

- `config/mcu-gen-config.py` con CPU, bus, memoria y DMA.
- `hw/vendor/safa/rtl/safa_wrapper.sv`.
- El `.core` de FuseSoC y todos los ficheros RTL producidos por HLS.
- El driver SAFA y su mapa de registros.
- La aplicación seleccionada, por ejemplo `sw/applications/genio_trans_mem_mem`.
- `genio_app_config.h` con tamaños derivados del artefacto HLS.
- `main.h` con la imagen de entrada embebida.

Si se proporciona `input_image_path`, el composer selecciona el modo OpenCV desde
`artifact.data["input_type"]`: `XF_8UC1` carga grayscale y `XF_8UC3` carga BGR.
Después redimensiona y empaqueta los bytes en palabras little-endian de 32 bits,
validando canales, tipo `uint8` y `input_words`. Sin imagen se utiliza un patrón
sintético determinista; otros tipos XF se rechazan explícitamente.
La plantilla seleccionada decide si esas palabras se enlazan en SRAM o en una seccion
flash-only; esta eleccion no se codifica en el individuo ni en la task.

## Hiperparámetros Del Sistema

Las claves consumidas directamente por el composer son:

| Clave | Efecto |
|---|---|
| `cpu` | Núcleo X-HEEP, por ejemplo `cv32e20` o `cv32e40px`. |
| `bus_type` | Topología de bus soportada por X-HEEP. |
| `dma_fifo_depth` | Profundidad interna del DMA. |
| `accelerator_fifo_depth` | Profundidad de las FIFO de entrada y salida de SAFA. |
| `accelerator_fifo_almost_full_margin` | Margen de anticipación de `almost_full`. |
| `memory_total_kib` | Capacidad SRAM total. |
| `memory_bank_size_kib` | Tamaño uniforme de cada banco. |
| `memory_interleaved_ratio` | Porcentaje de capacidad destinado a bancos entrelazados. El número derivado de bancos debe ser potencia de dos. |
| `memory_placement` | Colocación de código y datos. |

El composer deriva:

```text
interleaved_kib = memory_total_kib * memory_interleaved_ratio / 100
continuous_kib  = memory_total_kib - interleaved_kib
continuous_banks  = continuous_kib / memory_bank_size_kib
interleaved_banks = interleaved_kib / memory_bank_size_kib
```

Las capacidades continua y entrelazada deben ser divisibles por el tamaño de banco.
El ratio debe estar entre 0 y 99 porque el diseño actual necesita al menos un banco
continuo. `memory_placement="input_output_interleaved"` requiere al menos un banco
entrelazado. X-HEEP exige además que el número de bancos entrelazados sea una potencia
de dos. Un producto cartesiano válido es `memory_total_kib=[128,256,512]`,
`memory_bank_size_kib=[16,32]` y `memory_interleaved_ratio=[0,50]`.

Los valores derivados se conservan en metadata como:

```text
MEMORY_TOTAL_KIB
MEMORY_CONTINUOUS_KIB
MEMORY_INTERLEAVED_KIB
RAM_BANKS
INTERLEAVED_BANK_COUNT
INTERLEAVED_BANK_SIZE
```

## Tráfico Concurrente

El firmware utiliza dos canales DMA:

- Canal 0: transferencia streaming HW FIFO entre memoria y SAFA.
- Canal 1: copia memoria-memoria concurrente de 1024 palabras.

El DMA competidor se lanza inmediatamente después del DMA de SAFA. Esto representa
doble buffering o carga del siguiente frame y genera contención sostenida sin depender
de que la CPU mononúcleo ejecute accesos durante el acelerador.

## Contadores SAFA

SAFA expone por MMIO:

| Métrica | Significado |
|---|---|
| `safa_active_cycles` | Ciclos durante los estados activos de la transacción. |
| `safa_input_stall_cycles` | Ciclos en que HLS solicita entrada y la FIFO está vacía. |
| `safa_output_stall_cycles` | Ciclos en que HLS produce salida y la FIFO está llena. |
| `safa_dma_push_stall_cycles` | Ciclos con `push` DMA bloqueado en la entrada. |
| `safa_dma_pop_stall_cycles` | Ciclos con `pop` DMA sin salida disponible. |
| `safa_input_words` | Palabras aceptadas por SAFA. |
| `safa_output_words` | Palabras extraídas de SAFA. |

El firmware también informa ciclos de aplicación y estado final. Las variantes con SPI
añaden metricas de bytes, offsets y ciclos de
lectura o escritura flash sin cambiar las etiquetas comunes de SAFA.

## Formato De Log Y Métricas

El firmware emite líneas estables:

```text
GENIO_PERF:application:43807
GENIO_METRIC:safa_active_cycles:43807
GENIO_METRIC:safa_input_stall_cycles:120
GENIO_STATUS:0
```

La task convierte `GENIO_METRIC:nombre:valor` y `GENIO_PERF` en metricas locales
`xheep_verilator.*` dentro de `EvaluationOutput.metrics`; devuelve
`artifacts={}`. El executor antepone el id del step al agregarlas en
`Result.metrics`:

```text
xheep_verilator_simulation.xheep_verilator.safa_active_cycles
xheep_verilator_simulation.xheep_verilator.application_cycles
```

La simulación se considera fallida si falta `GENIO_STATUS`, si su valor no es cero o
si X-HEEP informa un `Program Finished with value` distinto de cero.
Los logs y `xheep_simulation.json` se escriben en el workspace, pero no se devuelven
como artefactos del workflow. Al limpiar el workspace tras un batch completado,
solo se retienen los archivos de `workspace/logs`; conservar los JSON requiere
`keep_all_individuals=True` o copiarlos fuera del workspace por separado.

## Uso Como Objetivos

Las metricas permanecen crudas en `Result.metrics`. Su direccion, normalizacion y
ponderacion se configuran en el `ObjectiveSet` de `OptimizationSession`, no en la task
X-HEEP. Por ejemplo, una escala estable para varias generaciones puede declarar:

```python
from genio import (
    MetricObjective,
    MinMaxNormalizer,
    NormalizationScope,
    ObjectiveSet,
    OptimizationDirection,
    WeightedMeanScalarizer,
)

objective_set = ObjectiveSet(
    objectives=(
        MetricObjective(
            "python_image_functional.mask_f1",
            OptimizationDirection.MAXIMIZE,
            name="quality",
            normalization_bounds=(0.0, 1.0),
        ),
        MetricObjective(
            "xheep_verilator_simulation.xheep_verilator.application_cycles",
            OptimizationDirection.MINIMIZE,
            name="cycles",
            normalization_bounds=(0.0, 10_000_000.0),
        ),
    ),
    normalizer=MinMaxNormalizer(NormalizationScope.FIXED),
    scalarizer=WeightedMeanScalarizer({"quality": 0.7, "cycles": 0.3}),
)
```

`ObjectiveRuntime` es interno y exclusivo de la sesion. Los valores objetivos se
registran mediante `StatisticsCollector.on_evaluated_batch`; cada algoritmo conserva
su propia semantica de `best_individuals()` y `ObjectiveSet` no analiza el historico.

## Diagnóstico

La task guarda stdout y stderr de cada comando en:

```text
<work_dir>/workspaces/<individual>/xheep_verilator_simulation/logs/
```

Al limpiar el workspace tras un batch completado, esos archivos se copian a
`<work_dir>/logs/<run_id>/<individual>/xheep_verilator_simulation/task/`.
El supervisor conserva aparte `stdout.log` y `stderr.log` del proceso Python en
`<work_dir>/logs/<run_id>/<individual>/xheep_verilator_simulation/`.

También se generan:

- `xheep_overlay_metadata.json`
- `xheep_run_metadata.json`
- `xheep_simulation.json`

El checkout aislado queda en `xheep_verilator_simulation/xheep`. Para comprobar que se
ejecuta el firmware correcto, `sw/build` debe seguir siendo un enlace simbólico y el
log de UART debe contener etiquetas `GENIO_*`, no la salida de `hello_world`.
