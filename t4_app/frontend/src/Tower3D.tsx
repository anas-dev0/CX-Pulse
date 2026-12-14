import { useEffect, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { diverge } from "./theme";

type Cell = { techno: string; bande: string | number | null; azimut: number | null; tilt_elec: number | null; active: any };

const TECH_COLOR: Record<string, number> = { "2G": 0x8f8f8f, "3G": 0x595959, "4G": 0x000000, "5G": 0xff7900 };
const TECH_Y: Record<string, number> = { "2G": 4.55, "3G": 4.95, "4G": 5.35, "5G": 5.75 };

/** Procedural antenna mast of one site: sectors at the real cell azimuths, beams tinted by voice QoE,
 *  expanding signal rings (ember when the site had incidents in the last 30 days). */
export default function Tower3D({ cells, qoe, incidents, height = 260 }: { cells: Cell[]; qoe: number | null; incidents: number; height?: number }) {
  const host = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = host.current;
    if (!el) return;
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const w = el.clientWidth;
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(w, height);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    el.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(38, w / height, 0.1, 100);
    camera.position.set(9.5, 7.5, 9.5);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.set(0, 3.4, 0);
    controls.enableDamping = true;
    controls.enablePan = false;
    controls.minDistance = 7;
    controls.maxDistance = 22;
    controls.maxPolarAngle = Math.PI * 0.49;
    controls.autoRotate = !reduce;
    controls.autoRotateSpeed = 0.9;

    scene.add(new THREE.HemisphereLight(0xffffff, 0xd0d0d0, 2.2));
    const sun = new THREE.DirectionalLight(0xffffff, 2.2);
    sun.position.set(6, 12, 4);
    scene.add(sun);

    // ground: salt-flat disc with compass ticks (north = -Z)
    const ground = new THREE.Mesh(new THREE.CircleGeometry(6.2, 72), new THREE.MeshStandardMaterial({ color: 0xebebeb, roughness: 1 }));
    ground.rotation.x = -Math.PI / 2;
    scene.add(ground);
    const ticks = new THREE.Group();
    for (let a = 0; a < 360; a += 30) {
      const t = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.01, a % 90 === 0 ? 0.6 : 0.3), new THREE.MeshBasicMaterial({ color: a === 0 ? 0xff7900 : 0xaaaaaa }));
      const r = THREE.MathUtils.degToRad(a);
      t.position.set(Math.sin(r) * 5.7, 0.01, -Math.cos(r) * 5.7);
      t.rotation.y = -r;
      ticks.add(t);
    }
    scene.add(ticks);

    // lattice mast: 4 tapered legs + braces
    const ink = new THREE.MeshStandardMaterial({ color: 0x262626, metalness: 0.6, roughness: 0.4 });
    const H = 6, b0 = 0.75, b1 = 0.22;
    const corner = (y: number, i: number) => {
      const s = b0 + (b1 - b0) * (y / H);
      const ang = Math.PI / 4 + (i * Math.PI) / 2;
      return new THREE.Vector3(Math.cos(ang) * s, y, Math.sin(ang) * s);
    };
    const strut = (a: THREE.Vector3, b: THREE.Vector3, r = 0.035) => {
      const len = a.distanceTo(b);
      const m = new THREE.Mesh(new THREE.CylinderGeometry(r, r, len, 6), ink);
      m.position.copy(a).add(b).multiplyScalar(0.5);
      m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), b.clone().sub(a).normalize());
      scene.add(m);
    };
    for (let i = 0; i < 4; i++) strut(corner(0, i), corner(H, i), 0.05);
    for (let k = 0; k < 6; k++) {
      const y0 = (k * H) / 6, y1 = ((k + 1) * H) / 6;
      for (let i = 0; i < 4; i++) {
        strut(corner(y1, i), corner(y1, (i + 1) % 4), 0.022);
        strut(corner(y0, i), corner(y1, (i + 1) % 4), 0.018);
      }
    }
    const platform = new THREE.Mesh(new THREE.TorusGeometry(0.62, 0.035, 8, 40), ink);
    platform.rotation.x = Math.PI / 2;
    platform.position.y = 5.15;
    scene.add(platform);

    // sectors from the inventory: one panel per (azimuth, technology)
    const qc = diverge(qoe ?? 50, 50, 8);
    const beamColor = new THREE.Color(`rgb(${qc.map(Math.round).join(",")})`);
    const seen = new Set<string>();
    const beams: THREE.Mesh[] = [];
    const azimuths = new Set<number>();
    for (const c of cells) {
      if (c.azimut == null || !Number.isFinite(c.azimut)) continue;
      const tech = (c.techno || "4G").toUpperCase().slice(0, 2);
      const az = Math.round(c.azimut / 5) * 5;
      const key = `${tech}-${az}`;
      if (seen.has(key)) continue;
      seen.add(key);
      azimuths.add(az);
      const r = THREE.MathUtils.degToRad(az);
      const dir = new THREE.Vector3(Math.sin(r), 0, -Math.cos(r));
      const y = TECH_Y[tech] ?? 5.2;
      const panel = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.34, 0.07),
        new THREE.MeshStandardMaterial({ color: TECH_COLOR[tech] ?? 0x5b6875, roughness: 0.5, metalness: 0.2 }));
      panel.position.copy(dir.clone().multiplyScalar(0.62)).setY(y);
      panel.lookAt(panel.position.clone().add(dir));
      scene.add(panel);
    }
    // one beam per azimuth, tilted down by the median electrical tilt
    for (const az of azimuths) {
      const r = THREE.MathUtils.degToRad(az);
      const tilts = cells.filter((c) => c.azimut != null && Math.abs(c.azimut - az) < 5 && c.tilt_elec != null).map((c) => c.tilt_elec as number);
      const tilt = THREE.MathUtils.degToRad(tilts.length ? tilts.sort((a, b) => a - b)[Math.floor(tilts.length / 2)] : 4);
      const cone = new THREE.Mesh(new THREE.ConeGeometry(1.35, 4.6, 40, 1, true),
        new THREE.MeshBasicMaterial({ color: beamColor, transparent: true, opacity: 0.2, side: THREE.DoubleSide, depthWrite: false }));
      cone.geometry.translate(0, -2.3, 0); // apex at origin
      cone.position.set(0, 5.2, 0);
      const dir = new THREE.Vector3(Math.sin(r) * Math.cos(tilt), -Math.sin(tilt), -Math.cos(r) * Math.cos(tilt));
      cone.quaternion.setFromUnitVectors(new THREE.Vector3(0, -1, 0), dir);
      scene.add(cone);
      beams.push(cone);
    }

    // signal rings
    const ringColor = incidents > 0 ? 0x8662c4 : 0xff7900;
    const rings = Array.from({ length: 3 }, (_, i) => {
      const m = new THREE.Mesh(new THREE.TorusGeometry(1, 0.018, 6, 90),
        new THREE.MeshBasicMaterial({ color: ringColor, transparent: true, opacity: 0.6, depthWrite: false }));
      m.rotation.x = Math.PI / 2;
      m.position.y = 5.2;
      m.userData.phase = i / 3;
      scene.add(m);
      return m;
    });

    const timer = new THREE.Timer();
    timer.connect(document);
    renderer.setAnimationLoop(() => {
      timer.update();
      const t = timer.getElapsed();
      const speed = incidents > 0 ? 0.28 : 0.42;
      for (const m of rings) {
        const k = reduce ? m.userData.phase : (t * speed + m.userData.phase) % 1;
        m.scale.setScalar(0.7 + k * 5.2);
        (m.material as THREE.MeshBasicMaterial).opacity = 0.55 * (1 - k);
      }
      beams.forEach((b, i) => ((b.material as THREE.MeshBasicMaterial).opacity = reduce ? 0.2 : 0.16 + 0.07 * Math.sin(t * 1.6 + i)));
      controls.update();
      renderer.render(scene, camera);
    });

    const ro = new ResizeObserver(() => {
      const nw = el.clientWidth;
      camera.aspect = nw / height;
      camera.updateProjectionMatrix();
      renderer.setSize(nw, height);
    });
    ro.observe(el);
    return () => {
      ro.disconnect();
      renderer.setAnimationLoop(null);
      timer.dispose();
      controls.dispose();
      scene.traverse((o: any) => {
        o.geometry?.dispose?.();
        (Array.isArray(o.material) ? o.material : o.material ? [o.material] : []).forEach((m: any) => m.dispose());
      });
      renderer.dispose();
      renderer.forceContextLoss();
      el.removeChild(renderer.domElement);
    };
  }, [cells, qoe, incidents, height]);

  return <div ref={host} className="tower" style={{ height }} aria-label="3D model of the site's antenna sectors" role="img" />;
}
