from PIL import Image, ImageDraw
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
    ):
    """
    Generate a single wind barb sprite.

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

    color : tuple
        RGBA drawing color.
    """

    if speed < 0:
        raise ValueError("Wind speed cannot be negative.")

    if resolution <= 0 or stem_length <= 0:
        raise ValueError("Resolution and stem length must be positive.")

    if line_width <= 0 or triangle_width <= 0 or barb_spacing <= 0:
        raise ValueError("Geometric parameters must be positive.")

    # Transparent canvas
    image = Image.new(
        "RGBA",
        (resolution + 2*buffer, resolution + 2*buffer),
        (0, 0, 0, 0)
    )

    draw = ImageDraw.Draw(image)

    # Center anchor: tip of wind barb
    cx = (resolution + 2*buffer) // 2
    cy = (resolution + 2*buffer) // 2

    # Stem extends upward from the anchor
    stem_tip = (cx, cy)
    stem_end = (cx, cy - stem_length)

    draw.line(
        [stem_tip, stem_end],
        fill=color,
        width=line_width
    )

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

        draw.polygon(
            triangle,
            fill=color
        )

        # Next position is measured from the triangle's bottom
        y += triangle_width
        if i == pennants - 1:
            y += barb_spacing


    # Draw full barbs
    for i in range(full_barbs):

        draw.line(
            [
                (cx, y),
                (cx + triangle_width, y - triangle_width * .6)
            ],
            fill=color,
            width=line_width
        )

        y += barb_spacing

    # Draw half barb, if needed
    if half_barb:

        half_length = triangle_width * 0.5

        draw.line(
            [
                (cx, y),
                (cx + half_length, y - half_length * .6)
            ],
            fill=color,
            width=line_width
        )


    # Save with transparency
    image.transpose(Image.Transpose.ROTATE_180).save(output, "PNG")

    return image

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
            )
