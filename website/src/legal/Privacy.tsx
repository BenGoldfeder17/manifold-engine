import { A, ContactLink, LEGAL_OPERATOR, LegalPage, Section, Short } from './LegalPage';

export function Privacy() {
  return (
    <LegalPage
      eyebrow="Privacy Policy"
      docTitle="Privacy Policy"
      title="Privacy Policy"
      intro={<>manifoldengine.dev is run by {LEGAL_OPERATOR} ("we", "us"). This policy explains what happens to information when you visit this site.</>}
    >
      <Short
        items={[
          'This site has no accounts, forms, cookies or ads, and we collect no personal information through it. Cloudflare counts page views without cookies.',
          'Cloudflare serves the site and Google Fonts serves its fonts; both see the technical details of your requests.',
          'The interactive demos run in your browser and load files only from this site.',
        ]}
      />

      <Section title="What we collect">
        <p>Nothing directly. The site has no sign-up, no forms, no cookies, no local storage, and no advertising or tracking scripts.</p>
      </Section>

      <Section title="Hosting">
        <p>manifoldengine.dev is served by Cloudflare. Its network processes the technical details of each request, such as your IP address and browser, to deliver the site and protect it from abuse, under <A href="https://www.cloudflare.com/privacypolicy/">Cloudflare's privacy policy</A>. The site counts page views with Cloudflare Web Analytics, which uses no cookies and builds no profile of you.</p>
      </Section>

      <Section title="Fonts">
        <p>The site's fonts load from Google Fonts (fonts.googleapis.com and fonts.gstatic.com), so Google receives your IP address and browser details when the page loads, under <A href="https://policies.google.com/privacy">Google's privacy policy</A>.</p>
      </Section>

      <Section title="The demos">
        <p>The portal lab, audio stage, material explorer and asset forge run entirely in your browser. They load their models, sounds and level files from manifoldengine.dev and send nothing back.</p>
      </Section>

      <Section title="GitHub">
        <p>Links to the engine's repository take you to GitHub. When you browse or clone it there, <A href="https://docs.github.com/en/site-policy/privacy-policies/github-general-privacy-statement">GitHub's privacy statement</A> applies.</p>
      </Section>

      <Section title="If you email us">
        <p>If you write to us, we use your address and message only to reply, and delete them when you ask.</p>
      </Section>

      <Section title="Children">
        <p>The site is not directed at children under 13, and we don't knowingly collect information from them.</p>
      </Section>

      <Section title="Your rights">
        <p>Because we hold no personal information from visits to this site, there is usually nothing for us to show, correct or delete. If you have emailed us, you can ask for a copy of what we hold or for its deletion. If you live in a place with a data-protection law (for example the EU, the UK or a US state such as California), those rights apply to you.</p>
      </Section>

      <Section title="Changes">
        <p>If this policy changes, the date at the top changes with it.</p>
      </Section>

      <Section title="Contact">
        <p>Questions about privacy: <ContactLink />.</p>
      </Section>
    </LegalPage>
  );
}
