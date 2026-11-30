// The three isolated documentation portals served by the backend.
// `blurb` and `examples` are only a FALLBACK: the backend generates a description and starter
// questions from the MDX docs after each sync (see GET /api/v1/suggestions) and the widget
// uses those whenever they exist.
export const PORTALS = {
  public: {
    label: 'Public',
    blurb: 'product overview, features and pricing',
    examples: [
      'What does Market Intelligence include?',
      'How does pricing work?',
      'How can business developers use the platform?',
    ],
  },
  client: {
    label: 'Client',
    blurb: 'dashboard, users and notifications',
    examples: [
      'How do I reset my password?',
      'How do I manage users?',
      'How do notifications work?',
    ],
  },
  admin: {
    label: 'Admin',
    blurb: 'signing in and user administration',
    examples: [
      'How do I sign in as an admin?',
      'How do I manage users?',
      "How do I reset a user's password?",
    ],
  },
};
