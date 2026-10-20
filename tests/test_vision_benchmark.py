import unittest

from src.evaluation.vision_benchmark import (
    DEFAULT_DEVICES,
    identification_metrics,
    model_name,
    parse_file_list,
    select_files,
)


BASE = "https://lesc.dinfo.unifi.it/VISION/dataset"

FILE_LIST = "\n".join(
    [
        f"{BASE}/D01_Samsung_GalaxyS3Mini/images/flat/D01_I_flat_{number:04d}.jpg"
        for number in range(1, 31)
    ]
    + [
        f"{BASE}/D01_Samsung_GalaxyS3Mini/images/nat/D01_I_nat_{number:04d}.jpg"
        for number in range(1, 21)
    ]
    + [
        f"{BASE}/D01_Samsung_GalaxyS3Mini/images/natWA/D01_I_natWA_{number:04d}.jpg"
        for number in range(1, 20)
    ]
    + [
        f"{BASE}/D01_Samsung_GalaxyS3Mini/images/natFBH/D01_I_natFBH_0001.jpg",
        f"{BASE}/D01_Samsung_GalaxyS3Mini/videos/flat/D01_V_flat_0001.mp4",
        f"{BASE}/D26_Samsung_GalaxyS3Mini/images/flat/D26_I_flat_0001.jpg",
    ]
)


def photo(
    device,
    condition,
    scores,
):
    return {
        "device": device,
        "condition": condition,
        "scores": scores,
    }


class TestFileList(
    unittest.TestCase
):

    def test_images_are_grouped_by_device_and_kind(
        self,
    ):
        index = parse_file_list(
            FILE_LIST
        )

        phone = index["D01_Samsung_GalaxyS3Mini"]

        self.assertEqual(
            (len(phone["flat"]), len(phone["nat"]), len(phone["natWA"])),
            (30, 20, 19),
        )
        self.assertNotIn(
            "natFBH",
            phone,
        )
        self.assertEqual(
            len(index["D26_Samsung_GalaxyS3Mini"]["flat"]),
            1,
        )

    def test_selection_is_reproducible_and_pairs_whatsapp_copies(
        self,
    ):
        index = parse_file_list(
            FILE_LIST
        )

        first = select_files(
            index,
            ["D01_Samsung_GalaxyS3Mini"],
            flat_count=20,
            test_count=10,
            seed=7,
        )

        self.assertEqual(
            first,
            select_files(
                index,
                ["D01_Samsung_GalaxyS3Mini"],
                flat_count=20,
                test_count=10,
                seed=7,
            ),
        )

        chosen = first["D01_Samsung_GalaxyS3Mini"]

        self.assertEqual(
            len(chosen["flat"]),
            20,
        )
        self.assertEqual(
            len(chosen["nat"]),
            10,
        )

        # Each WhatsApp copy is the copy of a chosen native photo.
        native_numbers = {
            url.rsplit("_", 1)[1]
            for url in chosen["nat"]
        }

        self.assertTrue(
            all(
                url.rsplit("_", 1)[1] in native_numbers
                for url in chosen["natWA"]
            )
        )

        # Photo 20 has no WhatsApp copy in the list, so it gets none.
        self.assertEqual(
            len(chosen["natWA"]),
            len(native_numbers - {"0020.jpg"}),
        )

    def test_default_devices_include_same_model_units(
        self,
    ):
        models = [
            model_name(device)
            for device in DEFAULT_DEVICES
        ]

        self.assertEqual(
            models.count("Apple_iPhone5c"),
            3,
        )
        self.assertEqual(
            models.count("Samsung_GalaxyS3Mini"),
            2,
        )


class TestMetrics(
    unittest.TestCase
):

    def test_identification_and_same_model_confusion(
        self,
    ):
        photos = [
            # Right phone, clear match.
            photo("D05_Apple_iPhone5c", "nat", {"D05_Apple_iPhone5c": 900, "D14_Apple_iPhone5c": 12, "D01_Samsung_GalaxyS3Mini": 8}),
            # Wrong unit of the same model wins.
            photo("D05_Apple_iPhone5c", "nat", {"D05_Apple_iPhone5c": 40, "D14_Apple_iPhone5c": 75, "D01_Samsung_GalaxyS3Mini": 5}),
            # Right phone, but below the match threshold.
            photo("D01_Samsung_GalaxyS3Mini", "nat", {"D05_Apple_iPhone5c": 3, "D14_Apple_iPhone5c": 4, "D01_Samsung_GalaxyS3Mini": 30}),
            # A WhatsApp copy: nothing matches.
            photo("D05_Apple_iPhone5c", "natWA", {"D05_Apple_iPhone5c": 9, "D14_Apple_iPhone5c": 11, "D01_Samsung_GalaxyS3Mini": 6}),
        ]

        native = identification_metrics(
            photos,
            "nat",
        )

        self.assertEqual(
            native["photos"],
            3,
        )
        self.assertAlmostEqual(
            native["identified_correctly"]["rate"],
            2 / 3,
        )
        self.assertEqual(
            native["wrong_unit_of_same_model"],
            1,
        )
        # Own-camera matches at PCE >= 60: only the first photo.
        self.assertEqual(
            native["true_match"]["count"],
            1,
        )
        # Pairs with another phone at PCE >= 60: the 75 against D14.
        self.assertEqual(
            native["false_match_same_model"]["count"],
            1,
        )
        self.assertEqual(
            native["false_match_same_model"]["pairs"],
            2,
        )
        self.assertEqual(
            native["false_match_other_model"]["count"],
            0,
        )

        whatsapp = identification_metrics(
            photos,
            "natWA",
        )

        self.assertEqual(
            whatsapp["true_match"]["count"],
            0,
        )


if __name__ == "__main__":
    unittest.main()
