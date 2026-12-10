import { A, ContactLink, GITHUB_URL, LEGAL_OPERATOR, LegalPage, Section, Short } from './LegalPage';

export function License() {
  return (
    <LegalPage
      eyebrow="License"
      docTitle="License"
      title="Free and open source: MIT or Apache-2.0"
      intro={<>Manifold Engine is made by {LEGAL_OPERATOR}. Anyone may use it, change it and ship games with it, commercially too, under either of two standard open-source licenses, at their choice.</>}
    >
      <Short
        items={[
          'Use, change and ship games with Manifold Engine, free and royalty-free, under MIT or Apache-2.0: you choose.',
          'Keep the copyright and license notices with copies of the engine.',
          'The Manifold Engine name and logo, and NVIDIA\'s optional DLSS SDK, are not part of the license.',
        ]}
      />

      <Section title="What the license covers">
        <p>All the code in the <A href={GITHUB_URL}>manifold-engine repository</A>, and the starter content pack (3D models, materials, textures, sounds, music and levels) that <code className="font-mono text-[13px] text-slate-200">manifold bake-assets</code> generates. The engine makes those assets from its own code, so the same license applies to them.</p>
      </Section>

      <Section title="Your choice of license">
        <p>Use the engine under the <A href={`${GITHUB_URL}/blob/main/LICENSE-MIT`}>MIT license</A> or the <A href={`${GITHUB_URL}/blob/main/LICENSE-APACHE`}>Apache License, Version 2.0</A>. MIT is short and permissive. Apache-2.0 is also permissive and adds an express patent license and a requirement to mark files you change. Pick whichever suits your project.</p>
      </Section>

      <Section title="What you need to do">
        <p>When you distribute the engine or a substantial part of it, including inside your game, include its copyright notice and the license text you chose. Under Apache-2.0, also note which files you changed.</p>
      </Section>

      <Section title="The games you make">
        <p>Your game, its code and its content are yours. License and sell it however you like; there are no royalties or fees.</p>
      </Section>

      <Section title="What the license does not cover">
        <ul className="space-y-2 list-disc pl-5 marker:text-sky-400">
          <li><span className="text-slate-300">The Manifold Engine name and logo.</span> Apache-2.0 (section 6) and MIT grant no trademark rights. You may say truthfully that your game is built with Manifold Engine.</li>
          <li><span className="text-slate-300">NVIDIA DLSS.</span> The optional DLSS support needs NVIDIA's DLSS SDK, which is proprietary and not included. If you build with it, get it from NVIDIA and follow NVIDIA's license.</li>
          <li><span className="text-slate-300">Dependencies.</span> The Rust crates the engine depends on keep their own licenses.</li>
        </ul>
      </Section>

      <Section title="Third-party notices">
        <p>The sharpening pass of the built-in upscaler is based on AMD FidelityFX Robust Contrast-Adaptive Sharpening (RCAS), which AMD publishes under the MIT license (Copyright © Advanced Micro Devices, Inc.).</p>
      </Section>

      <Section title="Contributions">
        <p>Unless you say otherwise, anything you contribute to the engine is licensed under the same MIT or Apache-2.0 terms, without additional conditions.</p>
      </Section>

      <Section title="No warranty">
        <p>Both licenses provide the engine "as is", without warranty of any kind. Read the license texts for the full terms.</p>
      </Section>

      <Section title="Contact">
        <p>Questions about licensing: <ContactLink />.</p>
      </Section>
    </LegalPage>
  );
}
