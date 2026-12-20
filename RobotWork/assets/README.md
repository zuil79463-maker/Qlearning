# 历史人物与终点素材

使用内置 image_gen 工具制作的四张 PNG，保留透明背景。人物依据用户提供的两张插画编辑；“楚”“汉”字牌为新生成图像。

| 文件 | 用途 |
| --- | --- |
| `qu_yuan.png` | 屈原，对应原蓝球 |
| `wang_zhaojun.png` | 王昭君，对应原红球 |
| `chu.png` | “楚”终点，对应原蓝圈 |
| `han.png` | “汉”终点，对应原红圈 |

素材由 `artwork.py` 按格子大小缓存缩放。显示名称沿用模型的 `blue` / `red` 数据键。
ROS 的 `historical_theme.py` 将同一组 PNG 接入 Gazebo 与 RViz 的带贴图网格，并同步人物位置。

## 生成与编辑提示词

### qu_yuan.png

Edit target: the SECOND attached reference image, the ink-and-watercolor painting of Qu Yuan (屈原), a bearded ancient Chinese scholar wearing a tall black scholar's headpiece and pale gray-green robes. The FIRST attached reference is Wang Zhaojun and is NOT the subject of this asset. Create ONE square transparent game portrait icon extracted from that exact Qu Yuan illustration. Preserve his recognizable face, beard, black headpiece, robe colors and traditional brushwork. Tight head-and-upper-chest crop, the face and beard should fill most of the square and remain recognizable at 36 pixels. Center the portrait, keep the complete headpiece, shoulders gently tapering at the bottom. Remove the mountain/river background and all calligraphy, signatures, seals and page edges. Do not add characters, frames, lettering or decorations. Real transparent alpha background, no checkerboard or painted background.

### wang_zhaojun.png

Edit target: the FIRST attached reference image, the traditional Chinese watercolor painting of Wang Zhaojun (王昭君), the young woman in an ornate black hairstyle and golden floral headdress, red-and-ivory robes, holding a pipa. The SECOND attached reference is Qu Yuan and is NOT the subject of this asset. Create ONE square transparent game portrait icon extracted from that exact Wang Zhaojun illustration. Preserve her recognizable face, elegant hairstyle, golden headdress, original red-and-ivory costume colors and fine painterly style. Tight head-and-upper-chest crop; the face and headdress should fill most of the square and be recognizable at 36 pixels. A little of the pipa neck may remain at the side, only if present in the crop. Remove the snow mountains, birds, banners, background and all calligraphy, seals and page edges. No added characters, labels, frames or decorations. Real transparent alpha background, no checkerboard.

### chu.png

Create ONE standalone square raster game destination icon for a traditional Chinese maze game. An elegant small pale parchment-and-ink seal plaque with a thin deep-indigo border and subtly aged paper texture, visually restrained and compatible with classical Chinese watercolor portraits. The only text is the exact Chinese character “楚” (Chu), in very large bold legible dark-indigo Chinese brush calligraphy centered on the plaque, filling about 80 percent of its interior. Keep all strokes correct and strong enough to read when the icon is displayed at 22 to 40 pixels. Front-facing orthographic square token, no perspective. A small transparent margin surrounds the plaque. Genuine transparent alpha outside the square plaque; no scenery, extra writing, watermark, English letters, symbols or mockup.

### han.png

Create ONE standalone square raster game destination icon for a traditional Chinese maze game. An elegant small pale parchment-and-ink seal plaque with a thin vermilion-red border and subtly aged paper texture, visually restrained and compatible with classical Chinese watercolor portraits. The only text is the exact SIMPLIFIED Chinese character “汉” (Han), in very large bold legible dark-vermilion Chinese brush calligraphy centered on the plaque, filling about 80 percent of its interior. Use 汉, not the traditional 漢. Keep the strokes correct and strong enough to read when the icon is displayed at 22 to 40 pixels. Front-facing orthographic square token, no perspective. A small transparent margin surrounds the plaque. Genuine transparent alpha outside the square plaque; no scenery, extra writing, watermark, English letters, symbols or mockup.

