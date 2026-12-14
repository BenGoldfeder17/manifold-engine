import { A, ContactLink, LEGAL_OPERATOR, LegalPage, Section, Short } from './LegalPage';

export function Terms() {
  return (
    <LegalPage
      eyebrow="Terms of Use"
      docTitle="Terms of Use"
      title="Terms of Use"
      intro={
        <>
          manifoldengine.dev is run by {LEGAL_OPERATOR} ("we", "us"). These terms cover this website. The Manifold
          Engine itself (its code and starter assets) comes under its non-commercial <A href="/license">license</A> instead.
        </>
      }
    >
      <Short
        items={[
          <>The engine is free for personal and non-commercial projects; commercial use requires a separate license from Ben Goldfeder. See the <A href="/license">License</A>.</>,
          'This website and the engine come with no warranty.',
          'Other companies named on this site own their names; we are not affiliated with them.',
        ]}
      />

      <Section title="Using this site">
        <p>You may read, link to and share this site. Don't attack it, overload it, or try to get around how it is served. By using the site you agree to these terms; if you don't, please don't use it.</p>
      </Section>

      <Section title="The engine and what you build">
        <p>Cloning, building, changing and shipping the engine, and the games you make with it, are governed by its <A href="/license">license</A>, not by these terms. You are responsible for your own games, their content and how you distribute them.</p>
        <p>Performance figures, screenshots and feature descriptions on this site come from our own builds on particular hardware. Your results will differ with your hardware, drivers and settings.</p>
      </Section>

      <Section title="Names and trademarks">
        <p>The Manifold Engine name and logo are ours. The engine's license does not grant rights to them, though you may say truthfully that your game is built with Manifold Engine.</p>
        <p>NVIDIA and DLSS are trademarks of NVIDIA Corporation. AMD, FidelityFX and FSR are trademarks of Advanced Micro Devices, Inc. Apple and Metal are trademarks of Apple Inc. Unreal and Unreal Engine are trademarks of Epic Games, Inc. Manifold Engine is not affiliated with, sponsored or endorsed by any of them. We name them only to describe compatibility and design inspiration; "Unreal-inspired" means exactly that and nothing more.</p>
      </Section>

      <Section title="Other websites">
        <p>Links to GitHub and other sites take you to services we don't run. Their own terms and policies apply there.</p>
      </Section>

      <Section title="No warranty">
        <p className="legal__strong">This website and the Manifold Engine are provided "as is" and "as available". To the fullest extent the law allows, we disclaim every warranty, express or implied, including merchantability, fitness for a particular purpose and non-infringement.</p>
      </Section>

      <Section title="Limits on our liability">
        <p><span className="legal__strong">To the fullest extent the law allows, we are not liable for indirect, incidental, special, consequential or punitive damages, or for lost data, profits or revenue, arising from this website or the engine. Our total liability for any claim is limited to US$50.</span> Some places don't allow these limits, so they may not apply to you.</p>
      </Section>

      <Section title="Changes">
        <p>We may change or take down the site. If these terms change, the date at the top changes with them.</p>
      </Section>

      <Section title="Law and disputes">
        <p>The laws of the State of Illinois govern these terms, without regard to conflict-of-laws rules. Any dispute goes to the state courts in Lake County, Illinois, or the United States District Court for the Northern District of Illinois, and both of us agree to those courts. Either of us may instead bring a claim in small-claims court where it qualifies. If you are a consumer living elsewhere, you keep any rights your local law gives you that these terms cannot take away.</p>
      </Section>

      <Section title="Contact">
        <p>Questions about these terms: <ContactLink />.</p>
      </Section>
    </LegalPage>
  );
}
