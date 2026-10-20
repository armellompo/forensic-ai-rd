import io
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.evaluation.resave_benchmark import (
    run_benchmark,
)


def save_jpeg(
    path,
    quality,
    exif,
):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    image = Image.new("RGB", (64, 48), (90, 140, 60))
    options = {"quality": quality}

    if exif:
        data = Image.Exif()
        data[272] = "Phone"
        options["exif"] = data

    image.save(path, "JPEG", **options)


class TestResaveBenchmark(
    unittest.TestCase
):

    def test_whatsapp_copies_are_flagged_and_native_photos_pass(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            files = {}

            for device, camera_quality in (("D01_Phone_A", 95), ("D02_Phone_B", 92)):
                paths = {"flat": [], "nat": [], "natWA": []}

                for number in range(4):
                    for kind, quality, exif in (
                        ("flat", camera_quality, True),
                        ("nat", camera_quality, True),
                        ("natWA", 75, False),
                    ):
                        relative = f"images/{device}/{kind}/{device[:3]}_I_{kind}_{number:04d}.jpg"
                        save_jpeg(root / relative, quality, exif)
                        paths[kind].append(relative)

                files[device] = paths

            # One native photo saved with a table the flats never used,
            # as a camera with adaptive compression would.
            save_jpeg(
                root / files["D02_Phone_B"]["nat"][0],
                88,
                True,
            )

            (root / "sample.json").write_text(
                json.dumps(
                    {
                        "devices": list(files),
                        "files": files,
                    }
                ),
                encoding="utf-8",
            )

            report = run_benchmark(
                root
            )

        whatsapp = report["conditions"]["natWA"]
        native = report["conditions"]["nat"]

        self.assertEqual(
            (whatsapp["flagged"]["count"], whatsapp["photos"]),
            (8, 8),
        )
        self.assertEqual(
            (native["flagged"]["count"], native["photos"]),
            (1, 8),
        )
        self.assertEqual(
            whatsapp["flag_counts"]["TABLES_NOT_FROM_CAMERA"],
            8,
        )
        self.assertEqual(
            whatsapp["median_quality"],
            75,
        )
        self.assertEqual(
            report["devices"]["D02_Phone_B"]["camera_table_variants"],
            1,
        )


if __name__ == "__main__":
    unittest.main()
