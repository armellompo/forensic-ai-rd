import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from src.evaluation.splice_training import (
    train_model,
)
from src.ingestion.images.splice_model import (
    PATCH_SIZE,
    build_model,
    load_model,
    predict_patches,
    save_model,
    score_photo,
)


def patches(
    count,
    sigma,
    seed,
):
    """Smooth content plus noise of a given strength, as uint8 patches."""

    rng = np.random.default_rng(seed)
    base = rng.integers(0, 256, (count, PATCH_SIZE, PATCH_SIZE)).astype(np.float32)
    base = np.stack([cv2.GaussianBlur(item, (0, 0), 4) for item in base])
    base = (base - base.min()) / (base.max() - base.min()) * 200 + 25

    noisy = base + rng.normal(0, sigma, base.shape)

    return np.clip(noisy, 0, 255).astype(np.uint8)


def toy_set(
    count,
    seed,
):
    """Label 1 = noisy patches, 0 = quiet ones: easy to learn."""

    x = np.concatenate([patches(count, 12, seed), patches(count, 1, seed + 1)])
    y = np.concatenate([np.ones(count), np.zeros(count)]).astype(np.uint8)

    return x, y


class TestSpliceModel(
    unittest.TestCase
):

    def test_model_gives_one_score_per_patch(
        self,
    ):
        model = build_model()

        output = model(
            torch.zeros(5, 1, PATCH_SIZE, PATCH_SIZE)
        )

        self.assertEqual(
            tuple(output.shape),
            (5, 1),
        )

    def test_high_pass_filters_stay_fixed(
        self,
    ):
        model = build_model()

        fixed = [
            parameter
            for name, parameter in model.named_parameters()
            if name.startswith("0.")
        ]

        self.assertTrue(
            fixed
        )
        self.assertTrue(
            all(not parameter.requires_grad for parameter in fixed)
        )

    def test_training_learns_an_easy_difference(
        self,
    ):
        train_x, train_y = toy_set(150, seed=0)
        validation_x, validation_y = toy_set(50, seed=10)

        model, history = train_model(
            train_x,
            train_y,
            validation_x,
            validation_y,
            epochs=3,
            batch_size=50,
            log=lambda message: None,
        )

        self.assertEqual(
            len(history),
            3,
        )
        self.assertGreater(
            max(epoch["validation_auc"] for epoch in history),
            0.9,
        )

        predictions = predict_patches(
            model,
            validation_x,
        )

        self.assertEqual(
            predictions.shape,
            (100,),
        )
        self.assertTrue(
            ((predictions >= 0) & (predictions <= 1)).all()
        )

    def test_saved_model_gives_the_same_answers(
        self,
    ):
        model = build_model()
        x, _ = toy_set(4, seed=3)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"

            save_model(model, path, {"note": "test"})
            loaded, info = load_model(path)

        self.assertEqual(
            info["note"],
            "test",
        )
        self.assertTrue(
            np.allclose(
                predict_patches(model, x),
                predict_patches(loaded, x),
                atol=1e-6,
            )
        )

    def test_photo_score_and_peak(
        self,
    ):
        model = build_model()
        image = Image.fromarray(patches(1, 5, seed=4)[0]).resize((200, 150))

        result = score_photo(
            model,
            image,
        )

        x0, y0, x1, y1 = result["peak"]

        self.assertTrue(
            0 <= result["score"] <= 1
        )
        self.assertEqual(
            (x1 - x0, y1 - y0),
            (PATCH_SIZE, PATCH_SIZE),
        )
        self.assertTrue(
            x1 <= 200 and y1 <= 150
        )

    def test_photo_smaller_than_a_patch_scores_zero(
        self,
    ):
        self.assertEqual(
            score_photo(build_model(), Image.new("L", (40, 30)))["score"],
            0.0,
        )

    def test_windows_above_a_level_are_counted(
        self,
    ):
        model = build_model()
        image = Image.fromarray(patches(1, 5, seed=4)[0]).resize((200, 150))

        everything = score_photo(model, image, level=0.0)
        nothing = score_photo(model, image, level=1.01)

        self.assertEqual(
            everything["windows_above"],
            everything["windows"],
        )
        self.assertEqual(
            nothing["windows_above"],
            0,
        )
        self.assertEqual(
            everything["top_scores"][0],
            everything["score"],
        )
        self.assertEqual(
            everything["top_scores"],
            sorted(everything["top_scores"], reverse=True),
        )


if __name__ == "__main__":
    unittest.main()
