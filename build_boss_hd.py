"""HIGH-DETAIL procedural build of the caged-skull boss. Z-up, metres, faces -Y.
python build_boss_hd.py -> boss_hd.glb (separate objects per material, vertex-colour weathering, dense displaced surfaces)"""
import numpy as np, trimesh
from trimesh.visual.material import PBRMaterial
V = lambda *a: np.array(a, float)
rng = np.random.default_rng(11)
norm = lambda v: v / (np.linalg.norm(v) + 1e-9)

# ---------------- noise ----------------
_D = [norm(rng.normal(size=3)) for _ in range(16)]; _PH = rng.uniform(0, 6.28, 16)
def fbm(P, f, octs=4):
    t = 0; a = 1; tot = 0
    for o in range(octs):
        for k in range(3):
            i = (o*3+k) % 16; t = t + a*np.sin(P @ _D[i] * f * 2**o + _PH[i]); tot += a
        a *= .5
    return t / tot                      # roughly -1..1

# ---------------- primitives ----------------
def frames(P, side=None):
    N = len(P); T = [norm(P[min(i+1, N-1)] - P[max(i-1, 0)]) for i in range(N)]
    s = V(0, 0, 1) if side is None else V(*side)
    if abs(np.dot(norm(s), T[0])) > .95: s = V(1, 0, 0)
    u = norm(s - np.dot(s, T[0])*T[0]); U = []; Vv = []
    for i in range(N):
        u = norm(u - np.dot(u, T[i])*T[i]); U.append(u); Vv.append(np.cross(T[i], u))
    return np.array(T), np.array(U), np.array(Vv)

def tube(path, radii, n=12, cap=True, closed=False, side=None):
    P = np.array(path, float); N = len(P); R = np.array(radii, float)
    if R.ndim == 0: R = np.full((N, 2), float(R))
    elif R.ndim == 1: R = np.stack([R, R], 1)
    if len(R) != N:
        tr = np.linspace(0, 1, len(R)); tn = np.linspace(0, 1, N)
        R = np.stack([np.interp(tn, tr, R[:, 0]), np.interp(tn, tr, R[:, 1])], 1)
    if closed:
        T = np.array([norm(P[(i+1) % N]-P[i-1]) for i in range(N)]); s = V(0, 0, 1) if side is None else V(*side)
        U = []; Vv = []
        for i in range(N):
            u = norm(s - np.dot(s, T[i])*T[i]); U.append(u); Vv.append(np.cross(T[i], u))
    else: T, U, Vv = frames(P, side)
    U = np.array(U); Vv = np.array(Vv)
    a = 2*np.pi*np.arange(n)/n; ca, sa = np.cos(a), np.sin(a)
    verts = (P[:, None, :] + U[:, None, :]*(R[:, 0, None, None]*ca[None, :, None]) + Vv[:, None, :]*(R[:, 1, None, None]*sa[None, :, None])).reshape(-1, 3)
    faces = []; rings = N if closed else N-1
    for i in range(rings):
        i2 = (i+1) % N
        for j in range(n):
            j2 = (j+1) % n; A, B, C, D = i*n+j, i2*n+j, i2*n+j2, i*n+j2; faces += [[A, B, C], [A, C, D]]
    verts = list(verts)
    if cap and not closed:
        for idx, rg in ((0, 0), (1, N-1)):
            verts.append(P[rg]); ci = len(verts)-1
            for j in range(n):
                j2 = (j+1) % n; faces.append([ci, rg*n+j2, rg*n+j] if idx == 0 else [ci, rg*n+j, rg*n+j2])
    m = trimesh.Trimesh(np.array(verts), np.array(faces), process=True)
    if not closed and m.volume < 0: m.invert()
    return m

def path(pts, n=24):          # Catmull-Rom, arclength-resampled to n pts
    p = np.array(pts, float); p = np.vstack([p[0], p, p[-1]]); out = []
    for i in range(1, len(p)-2):
        for t in np.linspace(0, 1, 40, endpoint=False):
            out.append(.5*((2*p[i]) + (-p[i-1]+p[i+1])*t + (2*p[i-1]-5*p[i]+4*p[i+1]-p[i+2])*t**2 + (-p[i-1]+3*p[i]-3*p[i+1]+p[i+2])*t**3))
    out.append(p[-2]); out = np.array(out)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(out, axis=0), axis=1))]; tt = np.linspace(0, s[-1], n)
    return np.stack([np.interp(tt, s, out[:, i]) for i in range(3)], 1)

def basis(z, x):
    z = norm(V(*z)); x = V(*x); x = norm(x - z*np.dot(x, z)); y = np.cross(z, x)
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2] = x, y, z; return M
def superq(c, half, e=.55, rot=(0, 0, 0), M=None, sub=3):
    m = trimesh.creation.icosphere(subdivisions=sub); d = m.vertices
    m.vertices = np.sign(d)*np.abs(d)**e*V(*half)
    if M is not None: m.apply_transform(M)
    m.apply_transform(trimesh.transformations.euler_matrix(*np.radians(rot))); m.apply_translation(V(*c)); return m
def sphere(c, s, sub=2):
    m = trimesh.creation.icosphere(subdivisions=sub); m.vertices *= V(*s); m.apply_translation(V(*c)); return m
def spike(base, d, L, r, n=7):
    d = norm(V(*d)); b = V(*base); return tube([b, b+d*L*.35, b+d*L*.7, b+d*L], [r, r*.7, r*.35, .003], n)
def claw(base, d, L, r, curl=(0, 0, -1), n=6):
    b = V(*base); d = norm(V(*d)); c = norm(V(*curl))
    return tube(path([b, b+d*L*.5, b+d*L*.85+c*L*.2, b+d*L*1.0+c*L*.65], 9), np.linspace(r, .0025, 9), n)
def limb(pts, r0, r1, n=14, ns=26, bulge=0., mod=None, flat=1.0):
    P = path(pts, ns); t = np.linspace(0, 1, ns); r = r0 + (r1-r0)*t
    r = r*(1+bulge*np.sin(t*np.pi*3)); 
    if mod is not None: r = r*mod(t)
    return tube(P, np.stack([r*flat, r/flat], 1), n), P, r
def tendons(P, r, k=3, rr=.008, off=.95, ang0=.4):
    T, U, Vv = frames(P); out = []
    for i in range(k):
        a = ang0 + 2*np.pi*i/k + .25*np.sin(np.linspace(0, 3, len(P))+i)
        pp = P + U*(r*off*np.cos(a))[:, None] + Vv*(r*off*np.sin(a))[:, None]
        out.append(tube(pp, rr*np.linspace(1.2, .6, len(P)), 6))
    return out
def ring(c, u, v, ru, rv, r, seg=10, n=6):
    c, u, v = V(*c), norm(V(*u)), norm(V(*v)); a = np.linspace(0, 2*np.pi, seg, endpoint=False)
    return tube([c+u*ru*np.cos(t)+v*rv*np.sin(t) for t in a], r, n=n, closed=True)
def chain(pts, step=.045, ru=.028, rv=.016, r=.0055):
    pa = path(pts, 120); out = []; acc = 0; k = 0
    for i in range(1, len(pa)):
        acc += np.linalg.norm(pa[i]-pa[i-1])
        if acc > step:
            acc = 0; t = norm(pa[i]-pa[i-1]); w = norm(np.cross(t, V(0, 0, 1)) + 1e-6*V(1, 0, 0)); w2 = np.cross(t, w)
            out.append(ring(pa[i], t, w if k % 2 == 0 else w2, ru, rv, r, 10, 6)); k += 1
    return trimesh.util.concatenate(out)
def rivets(pts, r=.009, n=1): return [sphere(p, (r, r, r*.7), 1) for p in pts]

def hand(w, d, sc=1., spread=(0, 1, 0), curl=(0, 0, -1), side=1):
    w = V(*w); d = norm(V(*d)); sp = norm(np.cross(d, V(*spread))); cv = norm(V(*curl)); out = []
    out.append(superq(w+d*.055*sc, (.05*sc, .02*sc, .06*sc), .6, M=basis(d, sp)))
    for kb in (-1.5, -.5, .5, 1.5):           # metacarpal tendons on back of hand
        pass
    for o, L0 in ((-1.5, .95), (-.5, 1.1), (.5, 1.05), (1.5, .85)):
        b = w+d*.105*sc+sp*o*.026*sc; dd = norm(d+sp*o*.08); P = [b]
        for L, c in zip((.07, .052, .04), (.35, .8, 1.1)):
            dd = norm(dd + cv*c*.55); P.append(P[-1]+dd*L*L0*sc)
        pp = path(P, 14); out.append(tube(pp, np.linspace(.0125*sc, .0085*sc, 14), 8))
        for q in P[:3]: out.append(sphere(q, (.0135*sc,)*3, 1))
        out.append(claw(P[-1], dd, .085*sc, .0085*sc, curl))
    b = w+d*.03*sc+sp*.05*sc*side; dd = norm(sp*side+d*.7); P = [b]
    for L, c in zip((.055, .045), (.3, .9)): dd = norm(dd+cv*c*.5); P.append(P[-1]+dd*L*sc)
    out.append(tube(path(P, 10), np.linspace(.014*sc, .009*sc, 10), 8)); out.append(claw(P[-1], dd, .07*sc, .009*sc, curl))
    return trimesh.util.concatenate(out)

G = {k: [] for k in ["Flesh", "Bone", "Armor", "Cloth", "Chains", "Sword", "Cage", "Blood", "Glow", "Mail"]}

# =============== LEGS ===============
for sx, hip, knee, ank, foot in [(-1, V(-.18, 0, 1.25), V(-.42, -.18, .72), V(-.47, -.08, .17), V(-.47, -.28, .05)),
                                 (1, V(.2, 0, 1.25), V(.42, -.1, .72), V(.58, .02, .17), V(.6, -.18, .05))]:
    m, P, r = limb([hip, hip*.5+knee*.5+V(0, .02, 0), knee, ank], .115, .055, 14, 28, .08); G["Flesh"].append(m); G["Flesh"] += tendons(P, r, 3, .009)
    G["Flesh"].append(sphere(knee, (.075, .075, .08), 2))
    th = limb([hip*.55+knee*.45, knee+V(0, -.01, .02)], .145, .115, 16, 8, 0, flat=1.12)[0]; G["Armor"].append(th)
    for t in (.2, .45, .7):                                     # thigh lames
        c = hip*(1-t)+knee*t; G["Armor"].append(superq(c+V(0, -.1, 0), (.14, .05, .045), .5, (15, 0, 0)))
    G["Armor"].append(superq(knee+V(0, -.09, .02), (.11, .07, .12), .6))          # poleyn
    for a in np.linspace(-.6, .6, 3): G["Armor"].append(spike(knee+V(.07*a, -.14, .02), (a*.5, -1, .25), .15, .028))
    G["Armor"] += rivets([knee+V(.06*x, -.16, .06*z) for x in (-1, 1) for z in (-1, 1)])
    sh, Ps, rs = limb([knee+V(0, 0, -.1), ank+V(0, 0, .12)], .105, .075, 16, 14, 0, mod=lambda t: 1+.06*np.clip(np.sin(t*6.28*3)*3, -1, 1)); G["Armor"].append(sh)
    G["Armor"].append(superq(ank+V(0, -.03, .0), (.085, .12, .06), .5))
    for i, z in enumerate((.12, .05)): G["Armor"].append(superq(foot+V(0, -.02, z-.02+.05*i), (.075, .14-.02*i, .035), .5))
    G["Armor"].append(spike(foot+V(0, -.13, .045), (0, -1, -.1), .26, .06, 8))
    G["Armor"].append(superq(foot+V(0, .05, .03), (.08, .13, .04), .55))
    G["Armor"] += rivets([ank+V(.07*x, -.08, .09) for x in (-1, 1)] + [knee+V(.05*x, -.02-.01*i, -.1+.08*i) for x in (-1, 1) for i in (0, 1, 2)])

# =============== TORSO ===============
sp = path([V(0, 0, 1.3), V(0, -.1, 1.7), V(-.1, -.22, 2.05), V(-.18, -.3, 2.32)], 40); tt = np.linspace(0, 1, 40)
tor = tube(sp, np.stack([np.interp(tt, [0, .5, 1], [.2, .24, .14]), np.interp(tt, [0, .5, 1], [.15, .15, .1])], 1), 20); G["Flesh"].append(tor)
G["Flesh"].append(sphere((0, -.02, 1.3), (.24, .17, .14), 3))
for i in range(9):                                       # ribs visible through the skin
    z = 1.58+i*.092; k = np.argmin(abs(sp[:, 2]-z)); c = sp[k]; a_ = .245-.012*i if i > 3 else .2+.012*i; b_ = .17
    ts = np.linspace(-2.5, 2.5, 18)
    rp = [c+V(a_*np.sin(t), -b_*np.cos(t)+.0, -.035*(1-abs(t)/2.5)*-1.0+.03*abs(t)/2.5*0) for t in ts]
    G["Bone"].append(tube(rp, np.linspace(.013, .01, 18), 7))
for i in range(15):                                      # vertebrae down the back
    t = i/14; k = int(2+t*34); p = sp[k]+V(0, .125, 0)
    G["Bone"].append(superq(p, (.032, .03, .024), .6, sub=2)); G["Bone"].append(spike(p+V(0, .02, 0), (0, 1, .5+.4*t), .08+.12*np.sin(np.pi*t)+.03, .014))
    for s in (-1, 1): G["Bone"].append(sphere(p+V(.05*s, 0, 0), (.02, .015, .014), 1))
G["Bone"].append(tube(path([V(-.2, -.3, 2.28), V(-.05, -.34, 2.34), V(.12, -.3, 2.3)], 12), .013, 6))   # clavicles
G["Bone"].append(tube(path([V(.12, -.3, 2.3), V(.3, -.2, 2.3), V(.44, -.12, 2.22)], 12), .014, 6))
G["Bone"].append(tube(path([V(-.2, -.3, 2.28), V(-.3, -.27, 2.3), V(-.4, -.22, 2.24)], 12), .014, 6))
for sgn, off in ((1, V(.18, .09, 2.1)), (-1, V(-.2, .08, 2.12))): G["Bone"].append(superq(off, (.1, .015, .12), .5, (0, 0, 20*sgn)))
G["Bone"].append(tube(path([V(0, -.28, 1.62), V(0, -.27, 1.95), V(-.06, -.31, 2.25)], 14), np.linspace(.016, .02, 14), 7))  # sternum
for i, (pts, r0) in enumerate([
    ([V(.1, .12, 2.15), V(.3, .26, 2.6), V(.62, .22, 2.95), V(.88, .05, 2.9)], .045),
    ([V(.05, .14, 2.3), V(.25, .3, 2.7), V(.4, .3, 3.1)], .038),
    ([V(-.1, .14, 2.3), V(-.18, .25, 2.7), V(-.12, .22, 3.05)], .032),
    ([V(.18, .1, 2.0), V(.5, .22, 2.35), V(.8, .1, 2.5)], .03)]):
    G["Bone"].append(tube(path(pts, 24), np.linspace(r0, .003, 24), 10))
    for j in range(1, 5):                                  # knuckle joints on the bone claws
        q = path(pts, 24)[j*4]; G["Bone"].append(sphere(q, (r0*(1-.2*j),)*3, 1))

# =============== BELT / SKIRT ===============
G["Armor"].append(tube([V(0, 0, 1.28)+V(.27*np.cos(a), .2*np.sin(a), 0) for a in np.linspace(0, 6.28, 20, endpoint=False)], [.035, .025], 8, closed=True))
G["Armor"].append(superq((.1, -.215, 1.28), (.06, .015, .06), .5)); G["Armor"].append(superq((.1, -.225, 1.28), (.03, .01, .03), .5))
for s in (-1, 1):
    G["Armor"].append(superq((.2*s+.04, -.2, 1.05), (.012, .01, .28), .6, (0, 0, 0)))     # crossing straps
    G["Armor"].append(superq((.2*s+.04, -.2, 1.05), (.07, .02, .015), .6, (0, 0, 20*s)))
for i, (c, e, rt) in enumerate([((-.31, -.08, 1.05), (.04, .2, .3), (0, 0, 8)), ((.33, -.06, 1.05), (.04, .2, .3), (0, 0, -8)), ((-.28, -.1, .8), (.04, .18, .22), (0, 0, 12)), ((.3, -.1, .8), (.04, .18, .22), (0, 0, -12))]):
    G["Armor"].append(superq(c, e, .5, rt))                                                  # hip tassets
    G["Armor"] += rivets([V(c[0]+(-.04 if c[0] > 0 else .04), c[1]-.12+.12*k, c[2]+.1) for k in (0, 1, 2)])
for sgn in (-1, 1): G["Armor"].append(spike(V(.3*sgn, -.1, 1.15), (sgn, -.2, .4), .2, .03))
for i in range(26):
    a = 2*np.pi*i/26; r0 = .27; L = rng.uniform(.45, .9); base = V(r0*np.cos(a), .21*np.sin(a), 1.25)
    out = V(np.cos(a)*.15, np.sin(a)*.15, 0); down = V(0, 0, -1); wv = rng.uniform(.04, .075); sd = V(-np.sin(a), np.cos(a), 0)
    pp = [base+(norm(down+out)*L*t)+V(0, 0, 0)+sd*.02*np.sin(t*7+i) for t in np.linspace(0, 1, 9)]
    G["Cloth"].append(tube(pp, np.stack([np.linspace(.012, .004, 9), np.concatenate([np.full(6, wv), np.linspace(wv, .004, 3)])], 1), 4, side=sd))
for ix in range(-6, 7):                                  # chainmail apron
    for iz in range(9):
        x = ix*.032+(.016 if iz % 2 else 0); z = 1.17-iz*.035; yy = -.2-.03*(1-(x/.22)**2)*0-.02*(x/.22)**2*-1
        G["Mail"].append(ring((x, -.235+.02*(x/.22)**2, z), (1, 0, 0), (0, .35, 1), .02, .02, .0035, 8, 5))
for iz in range(8):
    for iy in range(5):
        G["Mail"].append(ring((-.3, -.18+iy*.07+(.035 if iz % 2 else 0), .95-iz*.035), (0, 1, 0), (.35, 0, 1), .02, .02, .0035, 8, 5))

# =============== HEAD ===============
H = V(-.3, -.42, 2.6)
neck, Pn, rn = limb([V(-.18, -.3, 2.3), V(-.24, -.36, 2.45), H+V(0, .02, -.1)], .1, .065, 14, 10); G["Flesh"].append(neck); G["Flesh"] += tendons(Pn, rn, 4, .008)
sk = trimesh.creation.icosphere(subdivisions=4); sk.vertices *= V(.125, .15, .165)
def socket(v, c, rad, depth): return np.exp(-np.sum((v-c)**2, 1)/(2*rad**2))*depth
vv = sk.vertices.copy(); nn = vv/np.linalg.norm(vv, axis=1)[:, None]
for sx in (-1, 1): vv -= nn*socket(vv, V(.055*sx, -.13, .03), .032, .05)[:, None]
vv -= nn*socket(vv, V(0, -.15, -.03), .016, .04)[:, None]
for sx in (-1, 1): vv += nn*socket(vv, V(.08*sx, -.1, -.05), .03, .012)[:, None]            # cheekbones
sk.vertices = vv; sk.apply_translation(H); G["Bone"].append(sk)
G["Bone"].append(superq(H+V(0, -.065, -.19), (.1, .09, .028), .6, (-12, 0, 0)))               # lower jaw
G["Bone"].append(superq(H+V(0, -.09, -.12), (.085, .06, .02), .6))                            # upper palate
for i in range(9):
    x = -.07+i*.0175; G["Bone"].append(spike(H+V(x, -.14, -.135), (0, -.1, -1), .042+.01*(i % 2), .008, 5))
    G["Bone"].append(spike(H+V(x, -.14, -.2), (0, -.1, 1), .04+.012*(i % 2), .008, 5))
for sx in (-1, 1): G["Bone"].append(spike(H+V(.075*sx, -.12, -.2), (sx*.3, -.5, 1), .07, .011))     # canines
G["Glow"].append(sphere(H+V(0, -.1, -.165), (.07, .04, .025), 2))
for sx in (-1, 1): G["Glow"].append(sphere(H+V(.055*sx, -.14, .03), (.012, .01, .012), 1))
hd, _, _ = limb([H+V(0, .01, .14), H+V(.0, .06, -.05), V(-.18, 0, 2.2)], .175, .23, 18, 20); G["Cloth"].append(hd)
for sx in (-1, 1):
    for k in range(3):
        c0 = H+V(.14*sx, -.1+.05*k, -.2); G["Cloth"].append(tube(path([c0, c0+V(.03*sx, 0, -.2), c0+V(.05*sx, .01, -.38-.05*k)], 8), np.stack([np.linspace(.02, .004, 8), np.linspace(.04, .004, 8)], 1), 4, side=V(1, 0, 0)))
# cage helm
base = H+V(0, .02, 0)
def rr(z, r, nn_=18): return [base+V(r*np.cos(a), r*.95*np.sin(a), z) for a in np.linspace(0, 6.28, nn_, endpoint=False)]
for z, r in [(-.07, .2), (.04, .21), (.15, .205), (.27, .18)]: G["Cage"].append(tube(rr(z, r), [.012, .008], 4, closed=True))
for i in range(16):
    a = 2*np.pi*i/16; ca, sa = np.cos(a), np.sin(a)
    G["Cage"].append(tube(path([base+V(.2*ca, .19*sa, -.07), base+V(.215*ca, .205*sa, .08), base+V(.185*ca, .175*sa, .27)], 8), .0095, 4))
    G["Cage"] += rivets([base+V(r*ca, r*.95*sa, z) for z, r in [(-.07, .2), (.04, .21), (.15, .205), (.27, .18)]], .013)
    if i % 2 == 0: G["Cage"].append(spike(base+V(.18*ca, .17*sa, .27), (.25*ca, .25*sa, 1), .2+.12*rng.random(), .017, 6))
for ang in (0, 90):
    t = np.radians(ang); G["Cage"].append(tube(path([base+V(.18*np.cos(t), .17*np.sin(t), .27), base+V(0, 0, .33), base+V(-.18*np.cos(t), -.17*np.sin(t), .27)], 12), .01, 4))
G["Cage"].append(spike(base+V(0, 0, .33), (0, 0, 1), .26, .02))

# =============== ARMS ===============
SR = V(.45, -.1, 2.15); SL = V(-.42, -.22, 2.2)
G["Flesh"].append(sphere(SR, (.11, .1, .1), 3)); G["Flesh"].append(sphere(SL, (.1, .1, .1), 3))
def arm(pts, r0, r1, wrist_hand, plate=None):
    m, P, r = limb(pts, r0, r1, 14, 30, .1); G["Flesh"].append(m); G["Flesh"] += tendons(P, r, 3, .007)
    G["Flesh"].append(sphere(pts[1], (r[15]*1.35,)*3, 2))
    if wrist_hand: G["Flesh"].append(hand(*wrist_hand[:2], **wrist_hand[2]))
    return P, r
wR = V(.55, -.18, 1.3); wL = V(-.85, -.25, 1.05)
arm([SR, V(.75, -.1, 1.75), wR], .09, .05, (wR+V(0, 0, -.02), (0, -.2, -1), dict(sc=1., spread=(1, 0, 0), curl=(0, -1, 0))))
arm([SL, V(-.62, -.15, 1.7), wL], .085, .045, (wL, (-.2, -.3, -1), dict(sc=1.1, spread=(1, 0, 0), curl=(.3, -.2, -1)))) 
# vambraces (banded, spiked)
for pts, a, b in [([V(.74, -.1, 1.7), V(.65, -.12, 1.5), wR+V(0, 0, .1)], .125, .095), ([V(-.65, -.17, 1.68), V(-.75, -.2, 1.35), wL+V(0, 0, .05)], .12, .09)]:
    G["Armor"].append(limb(pts, a, b, 16, 20, 0, mod=lambda t: 1+.07*np.clip(np.sin(t*6.28*4)*3, -1, 1), flat=1.08)[0])
    Pq = path(pts, 6)
    for k in range(1, 5): G["Armor"].append(spike(Pq[k]+V(.0, -.0, 0)+V(1, .2, 0)*(a-.01*k), (1, .1, .5), .13-.01*k, .02))
    G["Armor"].append(superq(pts[0]+V(0, 0, .03), (.15, .13, .05), .5))
# left spiked pauldron: stacked lames
for i in range(4):
    G["Armor"].append(superq(SL+V(-.1-.012*i, 0, .1-.075*i), (.2-.012*i, .17-.01*i, .06), .5, (0, 4*i, 14)))
    G["Armor"] += rivets([SL+V(-.1-.012*i+.14*np.cos(a), .12*np.sin(a), .13-.075*i) for a in np.linspace(.3, 2.8, 4)], .012)
for i, d in enumerate([(-1, 0, .6), (-.6, -.6, .7), (-.3, .6, .8), (-1, .3, .3), (-.2, -.9, .5), (-.8, -.5, .1), (-.5, .8, .3)]):
    G["Armor"].append(spike(SL+V(-.1, 0, .1)+norm(V(*d))*.18, d, .24+.06*(i % 2), .032))
G["Armor"].append(superq(SR+V(.12, .0, -.02), (.1, .09, .05), .55, (0, 0, -20)))
for i, d in enumerate([(1, 0, .6), (.6, .5, .8), (.8, -.5, .4)]): G["Bone"].append(spike(SR+V(*d)*.1, d, .18, .026))
# extra arm 1: up and over
ex1 = [V(.3, .06, 2.15), V(.85, .1, 2.5), V(1.15, .0, 2.15), V(1.2, -.05, 1.9)]
arm(ex1, .065, .035, (ex1[-1], (.1, -.1, -1), dict(sc=1., spread=(1, 0, 0), curl=(-.4, -.2, -1))))
# extra arm 2: across belly
ex2 = [V(.15, -.15, 2.05), V(.5, -.38, 1.75), V(.1, -.42, 1.55)]
arm(ex2, .06, .035, (ex2[-1], (-1, -.2, -.3), dict(sc=1., spread=(0, 0, 1), curl=(0, .4, -1), side=-1)))
# extra arm 3: thin back arm
ex3 = [V(.25, .08, 2.2), V(.6, .2, 2.1), V(.95, .1, 1.7)]
arm(ex3, .05, .028, (ex3[-1], (.4, -.3, -1), dict(sc=.9, spread=(1, 0, 0), curl=(-.3, -.3, -1))))

# =============== CHAINS ===============
G["Chains"].append(chain([V(.32, -.3, 2.3), V(.12, -.37, 1.95), V(-.12, -.4, 1.55), V(-.3, -.12, 1.25)]))
G["Chains"].append(chain([V(-.28, -.16, 2.37), V(-.05, -.36, 2.38), V(.2, -.3, 2.33)], .04))
G["Chains"].append(chain([V(.93, -.1, 1.72), V(.97, -.12, 1.45), V(.95, -.16, 1.2), V(.94, -.18, 1.0)], .05))
G["Chains"].append(chain([V(-.33, -.1, 1.2), V(-.38, -.1, .95), V(-.4, -.08, .78)], .05))

# =============== GREATSWORD ===============
grip = path([V(.9, -.1, 1.75), V(.62, -.17, 1.38), V(.32, -.24, 1.02)], 24)
G["Sword"].append(tube(grip, .026, 10))
for i in range(2, 22, 2): G["Sword"].append(ring(grip[i], grip[i+1]-grip[i], (0, 1, 0), .03, .03, .006, 10, 5)) if False else None
for i in range(1, 22, 3):
    T_ = norm(grip[i+1]-grip[i]); a_ = norm(np.cross(T_, V(0, 1, 0))); b_ = np.cross(T_, a_)
    G["Sword"].append(tube([grip[i]+a_*.028*np.cos(t)+b_*.028*np.sin(t) for t in np.linspace(0, 6.28, 10, endpoint=False)], .0065, 5, closed=True))
G["Sword"].append(ring((.93, -.1, 1.8), (1, 0, .3), (0, 1, 0), .065, .065, .016, 16, 8))
G["Sword"].append(superq((.9, -.1, 1.74), (.04, .04, .04), .7))
G["Sword"].append(superq((.3, -.25, 1.0), (.03, .05, .3), .6, (0, -35, 0)))
for s in (-1, 1): G["Sword"].append(spike(V(.3, -.25, 1.0)+V(-.18*s, 0, .22*s)*0+V(.17*s, 0, .24*s)*-1*-1*0+V(.3*-s*0, 0, 0)+V(0, 0, 0)+(V(.17, 0, .12)*s*-1 if False else V(0, 0, 0)), (0, -.2, s), .01, .001)) if False else None
G["Sword"].append(spike(V(.22, -.25, 1.2), (-.5, -.15, 1), .22, .028)); G["Sword"].append(spike(V(.38, -.25, .82), (.5, -.15, -1), .2, .028))
bl = [V(.3, -.25, 1.0), V(-.1, -.3, .78), V(-.55, -.3, .5), V(-.95, -.3, .34), V(-1.3, -.3, .26), V(-1.52, -.3, .12), V(-1.55, -.3, .01)]
wd = [.05, .08, .13, .17, .19, .13, .008]; NB = 60; bp = path(bl, NB); tb = np.linspace(0, 1, NB)
wv = np.interp(tb, np.linspace(0, 1, 7), wd); thk = np.interp(tb, [0, .1, 1], [.02, .028, .03])
blade = tube(bp, np.stack([thk, wv], 1), 4, side=V(0, 1, 0)); G["Sword"].append(blade)
T_, U_, Vv_ = frames(bp, V(0, 1, 0)); up = np.array([v if v[2] > 0 else -v for v in Vv_])
G["Sword"].append(tube(bp+up*(wv*.88)[:, None], np.stack([thk*1.2, wv*.1], 1), 6, side=V(0, 1, 0)))     # thick spine
for k in range(6, NB-6, 2):                                  # serrated cutting edge
    p = bp[k]-up[k]*wv[k]; G["Sword"].append(spike(p, -up[k]*.8+T_[k]*.7, .06+.03*((k//2) % 2), .014, 4))
for k in range(4, NB-8, 5):                                  # vertebra ridge with holes
    p = bp[k]+up[k]*(wv[k]*1.0+.02); G["Bone"].append(superq(p, (.045, .035, .035), .6, M=basis(T_[k], V(0, 1, 0)), sub=2))
    G["Bone"].append(spike(p+up[k]*.02, up[k]+T_[k]*.3, .07, .016, 5))
    for s in (-1, 1): G["Bone"].append(sphere(p+V(0, .035*s, 0), (.017, .017, .017), 1))
    G["Sword"].append(sphere(bp[k]+up[k]*wv[k]*.4+V(0, -.028, 0), (.02, .006, .02), 1))
for k in range(8, NB-10, 4): G["Sword"].append(sphere(bp[k]+V(0, -.03, 0), (.011, .006, .011), 1))      # rivets
# blood: smears, drips, pool
for k in (28, 36, 44, 50): G["Blood"].append(superq(bp[k]+V(0, -.031, -.02), (.05+.01*k/50, .003, .03), .8, sub=2))
for k, L in ((30, .14), (38, .25), (46, .35), (52, .3), (55, .18)):
    p = bp[k]-up[k]*wv[k]*.95; G["Blood"].append(tube(path([p+V(0, -.03, 0), p+V(0, -.03, -L*.5), p+V(0, -.03, -L)], 8), np.linspace(.008, .006, 8), 6)); G["Blood"].append(sphere(p+V(0, -.03, -L-.006), (.01, .01, .014), 1))
G["Blood"].append(superq(V(-1.5, -.34, .003), (.22, .16, .004), .9, sub=2))

# ================= MATERIALS / SURFACE PASS =================
def fin(arr): return np.clip(arr, 0, 1)
def mixc(a, b, t): return a*(1-t[:, None])+b*t[:, None]
def flesh_fn(centers):
    def f(P, N):
        n1 = fbm(P, 28); n2 = fbm(P, 9); ridge = np.abs(np.sin(n2*5))
        d = .006*n1 + .004*(ridge-.5)
        pit = np.zeros(len(P))
        for c in centers: pit += np.exp(-np.sum((P-c)**2, 1)/(2*.03**2))
        d -= .02*np.clip(pit, 0, 1.3)
        base = V(.62, .42, .38)*(1+.12*n1[:, None]); dark = V(.32, .06, .06); bone = V(.82, .74, .56)
        c = mixc(base, dark, fin(pit*1.2)); c = mixc(c, bone, fin((n2-.35)*3)*(1-fin(pit)))
        c = mixc(c, V(.5, .1, .1), fin((ridge-.8)*3)*.5)
        return d, np.c_[fin(c), np.ones(len(P))]
    return f
def bone_fn(P, N):
    n = fbm(P, 45); n2 = fbm(P, 12); d = .0025*n + .002*np.abs(n2)
    c = mixc(V(.8, .72, .55), V(.35, .26, .15), fin((n2-.2)*2)*.8); c = c*(1+.1*n[:, None])
    return d, np.c_[fin(c), np.ones(len(P))]
def armor_fn(P, N):
    dent = .007*fbm(P, 9) + .003*fbm(P, 55) + .004*np.abs(fbm(P, 22)); r = fbm(P, 13)
    steel = V(.36, .35, .35)*(1+.15*fbm(P, 70)[:, None]); rust = V(.55, .22, .08)
    c = mixc(steel, rust, fin((r-.05)*2.2)); c = mixc(c, V(.28, .05, .04), fin((fbm(P+9, 7)-.5)*4)*.8)
    c = mixc(c, V(.12, .1, .1), fin(-(r+.2)*2)*.6)
    return dent, np.c_[fin(c), np.ones(len(P))]
def sword_fn(P, N):
    d = .004*fbm(P, 11) + .002*fbm(P, 50); r = fbm(P, 10)
    c = mixc(V(.42, .41, .41), V(.5, .22, .08), fin((r-.1)*2)); c = mixc(c, V(.3, .04, .04), fin((fbm(P+3, 6)-.3)*3))
    return d, np.c_[fin(c), np.ones(len(P))]
def cloth_fn(P, N):
    n = fbm(P, 35); return .004*n + .003*fbm(P, 90), np.c_[fin(mixc(V(.16, .15, .13), V(.28, .24, .18), fin(fbm(P, 8)*1.5))), np.ones(len(P))]
def flat(col): return lambda P, N: (np.zeros(len(P)), np.tile(np.r_[col, 1], (len(P), 1)))
def pits_from(parts, n=45):
    base = trimesh.util.concatenate(parts); return base.sample(n)

MAT = {"Flesh": ([1, 1, 1, 1], 0, .5), "Bone": ([1, 1, 1, 1], 0, .55), "Armor": ([1, 1, 1, 1], .8, .55), "Cloth": ([1, 1, 1, 1], 0, .95),
       "Chains": ([1, 1, 1, 1], .9, .45), "Sword": ([1, 1, 1, 1], .85, .45), "Cage": ([1, 1, 1, 1], .85, .6), "Blood": ([.25, .01, .01, 1], 0, .08),
       "Glow": ([1, .7, .15, 1], 0, .3), "Mail": ([1, 1, 1, 1], .9, .4)}
EDGE = {"Flesh": .022, "Bone": .016, "Armor": .02, "Cloth": .03, "Sword": .02, "Blood": .02}
FN = {"Flesh": flesh_fn(pits_from(G["Flesh"])), "Bone": bone_fn, "Armor": armor_fn, "Cloth": cloth_fn, "Sword": sword_fn,
      "Chains": flat(V(.3, .27, .25)), "Cage": flat(V(.34, .22, .15)), "Blood": flat(V(.3, .02, .02)), "Glow": flat(V(1, .75, .2)), "Mail": flat(V(.35, .34, .34))}
R = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float)
scene = trimesh.Scene(); tot = 0; PREV = {}
for k, parts in G.items():
    m = trimesh.util.concatenate(parts)
    if k in EDGE:
        v, f = trimesh.remesh.subdivide_to_size(m.vertices, m.faces, max_edge=EDGE[k]); m = trimesh.Trimesh(v, f, process=True)
    d, col = FN[k](m.vertices, m.vertex_normals)
    if k in EDGE and k != "Blood": m.vertices = m.vertices + m.vertex_normals*d[:, None]
    m.visual = trimesh.visual.ColorVisuals(m, vertex_colors=(col*255).astype(np.uint8))
    mat = MAT[k]; kw = dict(name=k, baseColorFactor=mat[0], metallicFactor=mat[1], roughnessFactor=mat[2])
    if k == "Glow": kw["emissiveFactor"] = [1, .65, .1]
    m.visual = trimesh.visual.TextureVisuals(material=PBRMaterial(**kw)) if False else m.visual
    m.apply_transform(R); _ = m.vertex_normals; PREV[k] = (m.vertices.copy(), m.faces.copy(), col.copy()); tot += len(m.faces)
    scene.add_geometry(m, node_name="Boss_"+k, geom_name="Boss_"+k); print(f"{k:7s} {len(m.vertices):8d} v {len(m.faces):8d} tris")
print("TOTAL tris", tot)
scene.export("/mnt/user-data/outputs/boss_hd.glb")
import pickle; pickle.dump(PREV, open("/tmp/prev.pkl", "wb"))

# ---- patch PBR materials into the GLB (keeps vertex colours as albedo) ----
import json, struct
path_ = "/mnt/user-data/outputs/boss_hd.glb"; b = open(path_, "rb").read()
jl, _ = struct.unpack("<II", b[12:20]); js = json.loads(b[20:20+jl]); rest = b[20+jl:]
mats = []
for mesh in js["meshes"]:
    k = mesh["name"].replace("Boss_", ""); col, met, rough = MAT[k]
    mt = {"name": k, "pbrMetallicRoughness": {"baseColorFactor": col, "metallicFactor": met, "roughnessFactor": rough}, "doubleSided": True}
    if k == "Glow": mt["emissiveFactor"] = [1, .65, .1]
    for p in mesh["primitives"]: p["material"] = len(mats)
    mats.append(mt)
js["materials"] = mats
nj = json.dumps(js, separators=(",", ":")).encode(); nj += b" "*((4-len(nj) % 4) % 4)
open(path_, "wb").write(struct.pack("<4sII", b"glTF", 2, 12+8+len(nj)+len(rest)) + struct.pack("<I4s", len(nj), b"JSON") + nj + rest)
print("GLB MB", round(len(open(path_, "rb").read())/1e6, 1))
