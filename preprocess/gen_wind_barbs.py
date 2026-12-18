from PIL import Image, ImageDraw, ImageFilter, ImageChops
from pathlib import Path

def generate_wind_barb(
    speed,
    output,
    resolution=256,
    line_width=3,
    triangle_width=18,
    barb_spacing=12,
    stem_length=90,
    buffer=0,
    color=(0, 0, 0, 255),
    shadow_color=(255, 255, 255, 220),
    shadow_spread=2,
    shadow_blur=2.0,
    shadow_offset=(0, 0),
    ):
    """
    Generate a single wind barb sprite with a shadow/halo behind it.

    Parameters
    ----------
    speed : float
        Wind speed in knots.

    output : str
        Output PNG filename.

    resolution : int
        Width and height of square sprite in pixels.

    line_width : int
        Width of the stem and barb lines.

    triangle_width : int
        Width of the base of a 50-knot pennant.

    barb_spacing : int
        Distance between successive barbs along the stem.

    stem_length : int
        Length of the main wind barb stem in pixels.

    buffer : int
        Transparent padding on each side. Should be >= shadow_spread +
        ~2*shadow_blur (plus any offset) so the shadow isn't clipped.

    color : tuple
        RGBA drawing color.

    shadow_color : tuple
        RGBA color of the shadow. Use a color that contrasts with `color`
        (light for a dark barb) so the sprite reads on any background.

    shadow_spread : int
        Pixels to grow the shadow outward from the sprite (0 = none).

    shadow_blur : float
        Gaussian blur radius applied to the shadow (0 = hard edge).

    shadow_offset : tuple
        (dx, dy) pixel offset of the shadow, in final (rotated) orientation.
        (0, 0) gives an even halo; e.g. (2, 2) gives a classic drop shadow.
    """

    if speed < 0:
        raise ValueError("Wind speed cannot be negative.")

    if resolution <= 0 or stem_length <= 0:
        raise ValueError("Resolution and stem length must be positive.")

    if line_width <= 0 or triangle_width <= 0 or barb_spacing <= 0:
        raise ValueError("Geometric parameters must be positive.")

    if shadow_spread < 0 or shadow_blur < 0:
        raise ValueError("Shadow spread and blur cannot be negative.")

    size = resolution + 2 * buffer

    # Transparent canvas
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)

    # Center anchor: tip of wind barb
    cx = size // 2
    cy = size // 2

    # Stem extends upward from the anchor
    stem_tip = (cx, cy)
    stem_end = (cx, cy - stem_length)

    draw.line([stem_tip, stem_end], fill=color, width=line_width)

    # Convert wind speed into standard meteorological units
    pennants = int(speed // 50)
    remainder = speed - pennants * 50

    full_barbs = int(remainder // 10)
    remainder -= full_barbs * 10

    half_barb = remainder >= 5

    # Barb attachment positions
    y = cy - stem_length

    # Draw pennants first, advancing the position to their bottom edges
    for i in range(pennants):
        triangle = [
            (cx, y),
            (cx + triangle_width, y),
            (cx, y + triangle_width),
        ]
        draw.polygon(triangle, fill=color)

        # Next position is measured from the triangle's bottom
        y += triangle_width
        if i == pennants - 1:
            y += barb_spacing

    # Draw full barbs
    for i in range(full_barbs):
        draw.line(
            [(cx, y), (cx + triangle_width, y - triangle_width * .6)],
            fill=color,
            width=line_width
        )
        y += barb_spacing

    # Draw half barb, if needed
    if half_barb:
        half_length = triangle_width * 0.5
        draw.line(
            [(cx, y), (cx + half_length, y - half_length * .6)],
            fill=color,
            width=line_width
        )

    # ---- Shadow ----
    # Build the shadow from the sprite's alpha channel
    mask = image.getchannel("A")

    if shadow_spread > 0:
        # MaxFilter size must be odd; this grows the shape by `shadow_spread` px
        mask = mask.filter(ImageFilter.MaxFilter(2 * shadow_spread + 1))

    if shadow_blur > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(shadow_blur))

    if shadow_offset != (0, 0):
        mask = ImageChops.offset(mask, shadow_offset[0], shadow_offset[1])

    # Apply the shadow color's own opacity
    sr, sg, sb, sa = shadow_color
    mask = mask.point(lambda a: a * sa // 255)

    shadow = Image.new("RGBA", (size, size), (sr, sg, sb, 0))
    shadow.putalpha(mask)

    # Composite sprite over its shadow
    result = Image.alpha_composite(shadow, image)

    # Save with transparency
    result.save(output, "PNG")

    return result

if __name__=="__main__":
    out_dir = Path("figures/windbarbs")
    #speeds = [75, 125, 150]
    speeds = list(range(5, 155, 5))

    for s in speeds:
        generate_wind_barb(
            speed=s,
            output=out_dir.joinpath(f"wind_barb_{s}.png"),
            resolution=128,
            line_width=2,
            triangle_width=14,
            barb_spacing=5,
            stem_length=40,
            buffer=2,
            color=(0, 0, 0, 255),
            shadow_color=(255, 255, 255, 140),
            shadow_spread=2,
            shadow_blur=1.5,
            shadow_offset=(0, 0),
            )
