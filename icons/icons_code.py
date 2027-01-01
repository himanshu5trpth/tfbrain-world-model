"""Small SVG icons.   python icons_code.py   saves every icon into the folder "svg"."""
K = "#000000"
# ---- small icons on a 13 x 13 field: ICON[name](colour) gives the SVG inside
P = lambda d, o, w=1.3, fill="none": f'<path d="{d}" fill="{fill}" stroke="{o}" stroke-width="{w}" stroke-linecap="round" stroke-linejoin="round"/>'
D = lambda x, y, r, f, o="none": f'<circle cx="{x}" cy="{y}" r="{r}" fill="{f}" stroke="{o}"/>'
def net(o): pts = [(2, 3), (2, 10), (6.5, 1.8), (6.5, 6.5), (6.5, 11.2), (11, 6.5)]; return "".join(P(f"M{a[0]} {a[1]}L{b[0]} {b[1]}", o, .7) for a in pts[:2] for b in pts[2:5]) + "".join(P(f"M{a[0]} {a[1]}L11 6.5", o, .7) for a in pts[2:5]) + "".join(D(*p, 1.5, o) for p in pts)
ICON = dict(net=net, signal=lambda o: P("M1 7H3L4.5 2.5L7 11L9 5L10 7H12", o), branch=lambda o: P("M6.5 3V6M3 10V6H10V10", o) + D(6.5, 2.4, 1.7, o) + D(3, 10.6, 1.7, o) + D(10, 10.6, 1.7, o),
 rule=lambda o: P("M6.5 2C4.4 1.4 4.6 3.5 4.4 6.5C4.2 9.6 4 11.4 2 11", o, 1.2) + P("M2.8 5.6H6", o, 1.1) + P("M7.6 6L11.4 11M11.4 6L7.6 11", o, 1.1), chart=lambda o: P("M1.8 1.5V11.2H11.8M3.6 8.6L6 5.6L8 7.2L11 3", o),
 dna=lambda o: P("M3 1.2C3 5 10 8 10 11.8M10 1.2C10 5 3 8 3 11.8", o, 1.2) + P("M4 3H9M4 10H9M5.4 5H7.8", o, .9), bars=lambda o: P("M2.5 11.5V2M5.5 11.5V5M8.5 11.5V8.4M11 11.5V10.8", o, 1.6), target=lambda o: D(6.5, 6.5, 5, "none", o) + D(6.5, 6.5, 2.4, "none", o) + D(6.5, 6.5, .9, o),
 lock=lambda o: f'<rect x="2.4" y="5.6" width="8.2" height="6" rx="1.3" fill="{o}"/>' + P("M4.2 5.4V4C4.2 .9 8.8 .9 8.8 4V5.4", o), eye=lambda o: P("M1 6.5C3.5 2.4 9.5 2.4 12 6.5C9.5 10.6 3.5 10.6 1 6.5Z", o, 1.1) + D(6.5, 6.5, 1.8, o), gate=lambda o: P("M1.2 10.6H5C7 10.6 6 2.6 8 2.6H11.8", o, 1.4) + P("M6.5 1V12", o, .6),
 clamp=lambda o: P("M1.5 2H11.5M1.5 11H11.5", o, 1.4) + P("M2.5 8C4.5 3 6 9.5 8 5.2C9 3.6 10 5 10.8 6", o, 1), judge=lambda o: P("M6.5 1.6V11.2M3.8 11.4H9.2M2.4 3.2H10.6", o, 1.1) + P("M.8 7.2L2.4 3.4L4 7.2C3.6 8.6 1.2 8.6 .8 7.2ZM9 7.2L10.6 3.4L12.2 7.2C11.8 8.6 9.4 8.6 9 7.2Z", o, .9),
 warn=lambda o: P("M6.5 1.4L12 11.4H1Z", o, 1.2) + P("M6.5 5V8", o, 1.3) + D(6.5, 9.7, .75, o), cross=lambda o: D(6.5, 6.5, 5, "none", o) + P("M4.4 4.4L8.6 8.6M8.6 4.4L4.4 8.6", o, 1.4), check=lambda o: D(6.5, 6.5, 5, "none", o) + P("M4 6.8L5.9 8.7L9.2 4.8", o, 1.4), label=lambda o: P("M1.6 1.8H6.6L11.8 7L7 11.8L1.6 6.6Z", o, 1.1) + D(4.2, 4.4, .9, o),
 stick=lambda o: P("M2 11.3H11M6.5 11V5.6", o, 1.5) + D(6.5, 3.6, 2.2, o), trophy=lambda o: P("M3.8 1.8H9.2V5C9.2 8.4 3.8 8.4 3.8 5ZM6.5 7.6V10.4M4.2 11.4H8.8M3.8 2.8H1.6C1.6 5.2 2.4 5.8 4 5.8M9.2 2.8H11.4C11.4 5.2 10.6 5.8 9 5.8", o, 1.1), loop=lambda o: P("M10.9 4.6A5 5 0 1 0 11.4 7.8", o, 1.4) + P("M11.6 1.8L11 4.8L8 4.4", o, 1.3),
 snow=lambda o: P("M6.5 1V12M1.8 3.8L11.2 9.2M11.2 3.8L1.8 9.2M5 2L6.5 3.4L8 2M5 11L6.5 9.6L8 11", o, 1.05), grid=lambda o: "".join(f'<rect x="{1.6 + 3.5 * i}" y="{1.6 + 3.5 * j}" width="2.6" height="2.6" rx=".8" fill="{o}"/>' for i in range(3) for j in range(3)), pin=lambda o: P("M6.5 12C3.6 8.4 2.6 6.8 2.6 5A3.9 3.9 0 0 1 10.4 5C10.4 6.8 9.4 8.4 6.5 12Z", o, 1.2) + D(6.5, 5, 1.3, o),
 spring=lambda o: P("M1 6.5H2.4L3.6 3L5.4 10L7.2 3L9 10L10.2 6.5H12", o, 1.2), wall=lambda o: P("M9 1.4V11.6M9 3L11.6 1.6M9 6L11.6 4.6M9 9L11.6 7.6M1.4 6.5H6.6M4.8 4.6L6.8 6.5L4.8 8.4", o, 1.2), dice=lambda o: f'<rect x="1.8" y="1.8" width="9.4" height="9.4" rx="2.4" fill="none" stroke="{o}" stroke-width="1.2"/>' + D(4.4, 4.4, 1, o) + D(8.6, 8.6, 1, o) + D(8.6, 4.4, 1, o) + D(4.4, 8.6, 1, o),
 same=lambda o: P("M2.5 4.6H10.5M2.5 8.4H10.5", o, 1.6), rub=lambda o: P("M1.4 10.8H11.6M2.6 8.4L4.4 6.6L6 8.4L7.8 6.6L9.6 8.4", o, 1.2) + P("M3 3.6H9.6M7.8 1.8L9.8 3.6L7.8 5.4", o, 1.2), cut=lambda o: D(3.2, 9.8, 1.7, "none", o) + D(9.8, 9.8, 1.7, "none", o) + P("M4.2 8.4L9.6 1.6M8.8 8.4L3.4 1.6", o, 1.2), line=lambda o: P("M1.8 11L11.2 2.2", o, 1.6) + D(3.4, 5.6, 1, o) + D(9.4, 8, 1, o), all=lambda o: P("M2 6.5H11M8 3.4L11.2 6.5L8 9.6", o, 1.4), norm=lambda o: P("M1.4 10.6C4.6 10.6 4.8 2.4 6.5 2.4S8.4 10.6 11.6 10.6", o, 1.3), probe=lambda o: D(5.4, 5.4, 3.6, "none", o) + P("M8.2 8.2L11.6 11.6", o, 1.7))


# ---- the person. mood: "" | "ask" (question mark) | "read" (tick). Field 27 x 27
def user_svg(mood=""):
    o = "#5E6B7E"; m = {"": "", "ask": f'<circle cx="21.4" cy="5.8" r="5" fill="#F5C1BD" stroke="#B85450" stroke-width=".9"/><path d="M19.8 4.8C19.8 2.6 23.1 2.6 23.1 4.6C23.1 5.8 21.5 5.8 21.5 7" fill="none" stroke="#8C3A36" stroke-width="1.1" stroke-linecap="round"/><circle cx="21.5" cy="8.6" r=".65" fill="#8C3A36"/>',
         "read": '<circle cx="21.4" cy="5.8" r="5" fill="#C4E1B9" stroke="#6BA04B" stroke-width=".9"/><path d="M18.9 6L20.8 7.9L24 4.2" fill="none" stroke="#3F6E27" stroke-width="1.3" stroke-linecap="round" stroke-linejoin="round"/>'}[mood]
    return f'<circle cx="13" cy="8" r="5" fill="#FFFFFF" stroke="{K}" stroke-width=".55"/><path d="M3.5 25C3.5 18.5 7.5 15.5 13 15.5S22.5 18.5 22.5 25Z" fill="#E6E6E6" stroke="{K}" stroke-width=".55" stroke-linejoin="round"/>{m}'

# ---- white icon on a small coloured tile (lock and eye). Field 16 x 16
def tile_svg(icon, colour): return f'<rect width="16" height="16" rx="3" fill="{colour}"/><g transform="translate(1.75 1.75) scale(.96)">{ICON[icon]("#FFFFFF")}</g>'

# ---- plus (sign "+") or times (sign "x") for the round nodes. r = radius
def sign_svg(r, sign="+"): return f'<g transform="rotate({0 if sign == "+" else 45} {r} {r})"><path d="M{r} {r * .45}V{r * 1.55}M{r * .45} {r}H{r * 1.55}" stroke="{K}" stroke-width="1.4" stroke-linecap="round"/></g>'

# ---- the big cross of "Not Ranked" (A2-history). Field 40 x 40
def cross_svg(fill="#F8CECC"): return D(20, 20, 17, fill, K) + P("M12 12L28 28M28 12L12 28", K, 4)

if __name__ == "__main__":
    import os
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "svg"); os.makedirs(here, exist_ok=True)
    def w(n, f, b): open(os.path.join(here, n + ".svg"), "w", encoding="utf-8").write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {f} {f}" width="{f * 8}" height="{f * 8}">{b}</svg>')
    for n in ICON: w(n, 13, ICON[n](K))
    for n in ("", "ask", "read"): w("user" + (n and "-" + n), 27, user_svg(n))
    w("tile-lock", 16, tile_svg("lock", "#555555")); w("tile-eye", 16, tile_svg("eye", "#5B3A7A")); w("plus", 15, sign_svg(7.5)); w("times", 26, sign_svg(13, "x")); w("not-ranked", 40, cross_svg()); print(len(os.listdir(here)), "icons in", here)
