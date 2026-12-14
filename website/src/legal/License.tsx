import { A, ContactLink, GITHUB_URL, LEGAL_OPERATOR, LegalPage, Section, Short } from './LegalPage';

export function License() {
  return (
    <LegalPage
      eyebrow="License"
      docTitle="License"
      title="Non-Commercial License (Commercial Licensing by Ben Goldfeder)"
      intro={<>Manifold Engine is made by {LEGAL_OPERATOR}. Anyone may use and modify it for personal and non-commercial projects, free of charge, as long as nothing is sold or monetized. Commercial use and business products require a separate commercial license granted exclusively by Ben Goldfeder.</>}
    >
      <Short
        items={[
          'Use, change, and share Manifold Engine for your own personal, hobby, learning, or research projects free of charge — as long as nothing is sold or monetized.',
          'You may not sell a game or product built with Manifold Engine, or use it in a business to build a commercial product, without a separate written commercial license.',
          'Only Ben Goldfeder can grant commercial licenses to businesses or individuals for commercial products.',
          'Keep the copyright notice and license file with copies of the engine.',
        ]}
      />

      <Section title="What the license covers">
        <p>All the code in the <A href={GITHUB_URL}>manifold-engine repository</A>, and the starter content pack (3D models, materials, textures, sounds, music and levels) that <code className="mono">manifold bake-assets</code> generates. The engine makes those assets from its own code, so the same <A href={`${GITHUB_URL}/blob/main/LICENSE`}>Manifold Engine Non-Commercial License</A> applies to them.</p>
      </Section>

      <Section title="Personal and non-commercial projects">
        <p>You may clone, build, modify, and use Manifold Engine for your own personal, educational, academic, research, or hobby projects at no cost. You may also share or publish those projects for free, provided there is no sale, paywall, in-app purchase, advertising, subscription, paid distribution, or other monetization.</p>
      </Section>

      <Section title="Commercial use and business licensing">
        <p>You may not sell anything built with Manifold Engine, monetize a project built with it, or use the engine inside or on behalf of a business to develop a commercial product without first executing a separate written commercial license agreement directly with Ben Goldfeder.</p>
        <p>Only Ben Goldfeder holds the authority to license Manifold Engine for commercial use or to a business for a commercial product. No other contributor, distributor, or licensee may grant commercial rights or sublicense the engine. To request a commercial license, contact <ContactLink />.</p>
      </Section>

      <Section title="What you need to do">
        <p>When you share or distribute the engine or a substantial part of it for non-commercial purposes, including inside a free non-commercial project, keep the copyright notice (<code className="mono">Copyright (c) 2026 Ben Goldfeder</code>) and a copy of the <A href={`${GITHUB_URL}/blob/main/LICENSE`}>LICENSE</A> file, and mark any changes you made to the engine.</p>
      </Section>

      <Section title="What the license does not cover">
        <ul className="legal__list">
          <li><span className="legal__term">The Manifold Engine name and logo.</span> The license grants no trademark rights. You may say truthfully that a non-commercial project is built with Manifold Engine.</li>
          <li><span className="legal__term">NVIDIA DLSS.</span> The optional DLSS support needs NVIDIA's DLSS SDK, which is proprietary and not included. If you build with it, get it from NVIDIA and follow NVIDIA's license.</li>
          <li><span className="legal__term">Dependencies.</span> The Rust crates the engine depends on keep their own licenses.</li>
        </ul>
      </Section>

      <Section title="Third-party notices">
        <p>The sharpening pass of the built-in upscaler is based on AMD FidelityFX Robust Contrast-Adaptive Sharpening (RCAS), which AMD publishes under the MIT license (Copyright © Advanced Micro Devices, Inc.).</p>
      </Section>

      <Section title="Contributions">
        <p>Unless agreed otherwise in writing, anything you contribute to the engine is licensed to Ben Goldfeder under both the Non-Commercial License and any separate commercial licenses Ben Goldfeder grants.</p>
      </Section>

      <Section title="No warranty">
        <p>The engine is provided "as is", without warranty of any kind. Read the <A href={`${GITHUB_URL}/blob/main/LICENSE`}>full license text</A> for complete terms.</p>
      </Section>

      <Section title="Commercial licensing contact">
        <p>For commercial licenses or licensing questions: <ContactLink />.</p>
      </Section>
    </LegalPage>
  );
}
