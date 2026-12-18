# Training manifests

Place images under `DATA_ROOT/images/` and the training JSON arrays under `DATA_ROOT/metadata/`. Paths in each row are relative to `DATA_ROOT`.

| Field | Value |
| --- | --- |
| `edit_image[0]` | Reference image before editing |
| `edit_image[1]` | Reference image after editing |
| `edit_image[2]` | Query image before editing |
| `image` | Edited target for the query |
| `prompt` | `Edit image 3 based on the transformation from image 1 to image 2.` |

The training launcher uses `style_train.json` for style change and `makeup_v2_train.json` for makeup transfer. Set `TRAIN_MANIFESTS` and `TRAIN_RATIOS` to use custom manifest names and sampling ratios, respectively. Both accept comma-separated values.

```bash
python datasets/validate.py --root "$DATA_ROOT"
```
